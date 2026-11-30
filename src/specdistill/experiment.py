"""Full experiment: distill the draft on domain traffic, then re-measure acceptance.

Stages (resumable; everything under cfg.out_dir):
  eval_data  eval/        prompts + teacher responses for the eval tasks (reused from a screen run if given)
  train_data train/<set>/       prompts from the *train* split + teacher responses, per training set
  topk       train/<set>/topk/  teacher top-k log-probs for every response token (sharded .pt)
  train      students/<draft>/  one fine-tuned draft per entry of `drafts` (objective + mix of sets)
  eval       eval_runs/<name>/       exact alpha of the base draft and of every trained draft
  report     results.md / results.json

Config: either one training set (`train` + `training.objectives`, stored in train/) or several
(`train_sets: {name: {tasks, n_per_task, seed}}` + `topk` + `drafts: [{name, objective, sets: {name: fraction}}]`).

Usage:
  python -m specdistill.experiment --config configs/experiment_he.yaml --stage all
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import yaml
from tqdm.auto import tqdm

from .losses import distill_loss
from .models import load_model, load_tokenizer, require_gpu_memory
from .pilot import _response_logits, append_jsonl, read_jsonl, stage_data, stage_generate, stage_report, stage_score


def _sub(cfg: dict, **kw) -> dict:
    c = dict(cfg)
    c.update(kw)
    return c


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------ config helpers
def _train_sets(cfg: dict) -> dict[str, dict]:
    """name -> set config. The legacy single `train` block is the set named ''."""
    return cfg["train_sets"] if "train_sets" in cfg else {"": cfg["train"]}


def _set_dir(out: Path, name: str) -> Path:
    return out / "train" / name if name else out / "train"


def _topk(cfg: dict) -> int:
    return cfg["topk"] if "train_sets" in cfg else cfg["train"]["topk"]


def _drafts(cfg: dict) -> list[dict]:
    if "drafts" in cfg:
        return cfg["drafts"]
    return [{"name": o, "objective": o, "sets": {"": 1.0}} for o in cfg["training"]["objectives"]]


# ---------------------------------------------------------------------- data
def stage_eval_data(cfg: dict, out: Path) -> None:
    d = out / "eval"
    d.mkdir(parents=True, exist_ok=True)
    src = cfg.get("reuse_eval_from")
    if src and Path(src, "generations.jsonl").exists() and not (d / "generations.jsonl").exists():
        shutil.copy(Path(src, "generations.jsonl"), d / "generations.jsonl")
        print(f"[eval_data] reusing teacher responses from {src}")
    ev = cfg["eval"]
    data = {k: v for k, v in ev.items() if k != "tasks"} | {"split": "eval"}
    sub = _sub(cfg, tasks=ev["tasks"], data=data)
    stage_data(sub, d)
    stage_generate(sub, d)  # only generates prompts that have no response yet


def stage_train_data(cfg: dict, out: Path) -> None:
    eval_ids = {r["id"] for r in read_jsonl(out / "eval" / "prompts.jsonl")}
    for name, tr in _train_sets(cfg).items():
        d = _set_dir(out, name)
        d.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in tr.items() if k not in ("tasks", "topk")} | {
            "split": "train", "eval_n": cfg["eval"]["n_per_task"], "eval_seed": cfg["eval"]["seed"]}
        sub = _sub(cfg, tasks=tr["tasks"], data=data)
        stage_data(sub, d)
        overlap = eval_ids & {r["id"] for r in read_jsonl(d / "prompts.jsonl")}
        if overlap:
            raise SystemExit(f"train/eval overlap in set {name!r}: {sorted(overlap)[:5]}")
        print(f"[train_data] set {name or 'train'}")
        stage_generate(sub, d)
        _free()  # the teacher from this set must be gone before the next set loads it again


@torch.no_grad()
def stage_topk(cfg: dict, out: Path) -> None:
    k, size = _topk(cfg), 256
    todo = []
    for name in _train_sets(cfg):
        d = _set_dir(out, name)
        gens = [g for g in read_jsonl(d / "generations.jsonl") if g["response_ids"]]
        shard_dir = d / "topk"
        shard_dir.mkdir(exist_ok=True)
        shards = [gens[i : i + size] for i in range(0, len(gens), size)]
        todo += [(shard_dir / f"shard_{j:04d}.pt", s) for j, s in enumerate(shards)
                 if not (shard_dir / f"shard_{j:04d}.pt").exists()]
    if not todo:
        print("[topk] nothing to do")
        return
    require_gpu_memory([cfg["teacher"]])
    tok = load_tokenizer(cfg.get("tokenizer", cfg["teacher"]))
    teacher = load_model(cfg["teacher"], tok, cfg.get("dtype", "bfloat16"))
    for path, shard in tqdm(todo, desc="topk shards"):
        rec = {"ids": [], "prompt_ids": [], "response_ids": [], "idx": [], "logp": []}
        for g in shard:
            logp = torch.log_softmax(_response_logits(teacher, g["prompt_ids"], g["response_ids"]).float(), -1)
            v, i = logp.topk(k, dim=-1)
            rec["ids"].append(g["id"])
            rec["prompt_ids"].append(g["prompt_ids"])
            rec["response_ids"].append(g["response_ids"])
            rec["idx"].append(i.to(torch.int32).cpu())
            rec["logp"].append(v.to(torch.float16).cpu())
        torch.save(rec, path)
    del teacher
    _free()


# --------------------------------------------------------------------- train
def _load_examples(set_dir: Path, max_len: int) -> list[dict]:
    ex = []
    for p in sorted((set_dir / "topk").glob("shard_*.pt")):
        rec = torch.load(p)
        for n in range(len(rec["ids"])):
            pr, rs = rec["prompt_ids"][n], rec["response_ids"][n]
            rs_len = min(len(rs), max_len // 2)
            pr = pr[-(max_len - rs_len):]  # keep the end of the prompt if too long
            ex.append({"id": rec["ids"][n], "prompt": pr, "resp": rs[:rs_len],
                       "idx": rec["idx"][n][:rs_len].long(), "logp": rec["logp"][n][:rs_len]})
    return ex


def _mix(out: Path, sets: dict[str, float], max_len: int, seed: int = 0) -> list[dict]:
    """Training examples for one draft: the given fraction of each set, stratified by task
    (a fixed random subset, so two drafts using 0.5 of a set see the same half)."""
    ex = []
    for name, frac in sets.items():
        by_task: dict[str, list[dict]] = {}
        for e in _load_examples(_set_dir(out, name), max_len):
            by_task.setdefault(e["id"].split("/")[0], []).append(e)
        for task, items in sorted(by_task.items()):
            items = sorted(items, key=lambda e: e["id"])
            random.Random(seed).shuffle(items)
            ex += items[: round(frac * len(items))]
    return ex


def _batch(examples: list[dict], k: int, pad_id: int, device: str):
    L = max(len(e["prompt"]) + len(e["resp"]) for e in examples)
    ids = torch.full((len(examples), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(examples), L), dtype=torch.long)
    rows, cols, targets, t_idx, t_logp = [], [], [], [], []
    for b, e in enumerate(examples):
        seq = e["prompt"] + e["resp"]
        ids[b, : len(seq)] = torch.tensor(seq)
        mask[b, : len(seq)] = 1
        P, R = len(e["prompt"]), len(e["resp"])
        rows += [b] * R
        cols += list(range(P - 1, P + R - 1))  # position t predicts token t+1
        targets += e["resp"]
        t_idx.append(e["idx"][:, :k])
        t_logp.append(e["logp"][:, :k])
    to = lambda x: x.to(device)
    return (to(ids), to(mask), to(torch.tensor(rows)), to(torch.tensor(cols)), to(torch.tensor(targets)),
            to(torch.cat(t_idx)), to(torch.cat(t_logp)))


def train_one(cfg: dict, out: Path, draft: dict) -> Path:
    name, objective = draft["name"], draft["objective"]
    dst = out / "students" / name
    if (dst / "DONE").exists():
        print(f"[train] {name}: done already")
        return dst
    tc = cfg["training"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(tc.get("seed", 0))
    tok = load_tokenizer(cfg.get("tokenizer", cfg["teacher"]))
    model = load_model(cfg["student"], tok, "float32", device)  # fp32 master weights, bf16 autocast
    model.train()
    model.config.use_cache = False
    if tc.get("grad_checkpointing", True) and device == "cuda":
        model.gradient_checkpointing_enable()

    k = draft.get("k", tc["k"])  # teacher log-probs used by the loss (<= the stored top-k)
    if k > _topk(cfg):
        raise SystemExit(f"draft {name}: k={k} > stored topk={_topk(cfg)}")
    examples = _mix(out, draft["sets"], tc["max_len"])
    rng = random.Random(tc.get("seed", 0))
    micro, accum, epochs = tc["micro_batch"], tc["grad_accum"], tc["epochs"]
    steps = math.ceil(len(examples) / (micro * accum)) * epochs
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=0.0, betas=(0.9, 0.95))
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    body, head = model.model, model.lm_head
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else torch.autocast("cpu", enabled=False)
    log, step, t0 = [], 0, time.time()
    print(f"[train] {name} ({objective} on {draft['sets']}): {len(examples)} sequences, {steps} steps, k={k}")
    pbar = tqdm(total=steps, desc=f"train {name}")
    for _ in range(epochs):
        rng.shuffle(examples)
        batches = [examples[i : i + micro] for i in range(0, len(examples), micro)]
        for bi in range(0, len(batches), accum):
            group = batches[bi : bi + accum]
            total = 0.0
            for mb in group:
                ids, mask, rows, cols, tgt, t_idx, t_logp = _batch(mb, k, tok.pad_token_id, device)
                with amp:
                    h = body(input_ids=ids, attention_mask=mask).last_hidden_state[rows, cols]
                    logits = head(h)
                loss = distill_loss(objective, logits, tgt, t_idx, t_logp) / len(group)
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.append({"step": step, "loss": total, "lr": sched.get_last_lr()[0]})
            pbar.update(1)
            if step % 10 == 0:
                pbar.set_postfix(loss=f"{total:.4f}")
    pbar.close()
    dst.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    (dst / "train_log.json").write_text(json.dumps({"draft": draft, "objective": objective, "k": k, "minutes": (time.time() - t0) / 60,
                                                    "steps": steps, "log": log}), encoding="utf-8")
    (dst / "DONE").write_text("ok", encoding="utf-8")
    del model, opt
    _free()
    return dst


def stage_train(cfg: dict, out: Path) -> None:
    for draft in _drafts(cfg):
        train_one(cfg, out, draft)


# ---------------------------------------------------------------------- eval
def _students(cfg: dict, out: Path) -> list[tuple[str, str]]:
    runs = [("base", cfg["student"])]
    for draft in _drafts(cfg):
        d = out / "students" / draft["name"]
        if (d / "DONE").exists():
            runs.append((draft["name"], str(d)))
    return runs


def stage_eval(cfg: dict, out: Path) -> None:
    for name, path in _students(cfg, out):
        d = out / "eval_runs" / name
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "generations.jsonl").exists():
            shutil.copy(out / "eval" / "generations.jsonl", d / "generations.jsonl")
        sub = _sub(cfg, student=path, tokenizer=cfg.get("tokenizer", cfg["teacher"]))
        print(f"[eval] {name}")
        stage_score(sub, d)
        _free()
        stage_report(sub, d)


def stage_results(cfg: dict, out: Path) -> dict:
    runs = {}
    for name, _ in _students(cfg, out):
        p = out / "eval_runs" / name / "summary.json"
        if p.exists():
            runs[name] = json.loads(p.read_text(encoding="utf-8"))["tasks"]
    if not runs:
        print("[results] no eval runs yet")
        return {}
    tasks = sorted(next(iter(runs.values())).keys())
    base = runs.get("base", {})
    lines = ["| draft | " + " | ".join(f"{t} α T=1 (Δ) | tok/step" for t in tasks) + " | " +
             " | ".join(f"{t} α greedy" for t in tasks) + " |",
             "|---|" + "---|---|" * len(tasks) + "---|" * len(tasks)]
    for name, tk in runs.items():
        cells = [name]
        for t in tasks:
            a = tk[t]["T=1.0"]["alpha"]
            d = a - base[t]["T=1.0"]["alpha"] if t in base else 0.0
            cells += [f"{a:.3f} ({d:+.3f})", f"{tk[t]['T=1.0']['tokens_per_step_empirical']:.2f}"]
        cells += [f"{tk[t]['T=0.0']['alpha']:.3f}" for t in tasks]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (out / "results.md").write_text(md + "\n", encoding="utf-8")
    (out / "results.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")
    print(md)
    return runs


def stage_topk_stats(cfg: dict, out: Path) -> dict:
    """How much teacher probability the stored top-k covers, per k, plus storage per token
    (int32 index + fp16 log-prob = 6 bytes per stored entry)."""
    K = _topk(cfg)
    ks = sorted({k for k in (1, 4, 16, 64, 256) if k <= K} | {K})
    stats = {}
    for name in _train_sets(cfg):
        mass = {k: [] for k in ks}
        for p in sorted((_set_dir(out, name) / "topk").glob("shard_*.pt")):
            for lp in torch.load(p)["logp"]:
                cum = lp.float().exp().cumsum(-1)  # sorted descending by topk
                for k in ks:
                    mass[k].append(cum[:, k - 1])
        stats[name or "train"] = {
            str(k): {"mean_mass": float(torch.cat(v).mean()), "p10_mass": float(torch.cat(v).quantile(0.1)),
                     "bytes_per_token": 6 * k} for k, v in mass.items()}
    (out / "topk_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for s, d in stats.items():
        print(f"[topk_stats] {s}: " + ", ".join(f"k={k} mass {v['mean_mass']:.3f} (p10 {v['p10_mass']:.3f})"
                                                for k, v in d.items()))
    return stats


STAGES = {"eval_data": stage_eval_data, "train_data": stage_train_data, "topk": stage_topk, "topk_stats": stage_topk_stats,
          "train": stage_train, "eval": stage_eval, "results": stage_results}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out_dir or cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    for name in (STAGES if args.stage == "all" else [args.stage]):
        t0 = time.time()
        STAGES[name](cfg, out)
        _free()
        print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
