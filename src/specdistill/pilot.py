"""Pilot: how well does an *untrained* small draft model accept on patent traffic
versus general traffic?

Stages (each is resumable and writes into cfg.out_dir):
  data      -> prompts.jsonl       patent prompts + general-domain control prompts
  generate  -> generations.jsonl   teacher responses (the text the draft must predict)
  score     -> scores.jsonl        exact per-token acceptance alpha of the student
  report    -> summary.json / .md  per-task aggregates

Usage:
  python -m specdistill.pilot --config configs/pilot.yaml --stage all
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from . import data as D
from .acceptance import expected_tokens_empirical, expected_tokens_iid, token_alpha
from .models import check_same_vocab, load_model, load_tokenizer, require_gpu_memory
from .prompts import CONTROL_TASKS, PATENT_TASKS, to_chat_ids


# ----------------------------------------------------------------------------- io
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- data
def stage_data(cfg: dict, out: Path) -> None:
    path = out / "prompts.jsonl"
    if path.exists():
        print(f"[data] {path} exists, skipping")
        return
    dc = cfg["data"]
    patents = D.load_patents(dc["source"], n=dc["n_per_task"], seed=dc["seed"], split=dc.get("split", "eval"))
    print(f"[data] loaded {len(patents)} patents")
    rows = []
    for task in cfg["tasks"]:
        fn = PATENT_TASKS[task]
        for p in patents:
            rows.append({"id": f"{task}/{p['application_number']}", "task": task, "domain": "patent",
                         "cpc": p.get("cpc_label", ""), "prompt": fn(p)})
    if cfg.get("control"):
        wiki = D.load_control_wikitext(n=dc["n_per_task"], seed=dc["seed"])
        for w in wiki:
            rows.append({"id": f"continue_wikipedia/{w['id']}", "task": "continue_wikipedia",
                         "domain": "general", "cpc": "", "prompt": CONTROL_TASKS["continue_wikipedia"](w)})
    append_jsonl(path, rows)
    print(f"[data] wrote {len(rows)} prompts -> {path}")


# ----------------------------------------------------------------------- generate
@torch.no_grad()
def stage_generate(cfg: dict, out: Path) -> None:
    prompts = read_jsonl(out / "prompts.jsonl")
    path = out / "generations.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    todo = [p for p in prompts if p["id"] not in done]
    if not todo:
        print("[generate] nothing to do")
        return

    gc = cfg["generation"]
    require_gpu_memory([cfg["teacher"]])
    tok = load_tokenizer(cfg.get("tokenizer", cfg["teacher"]))
    tok.padding_side = "left"
    model = load_model(cfg["teacher"], tok, cfg.get("dtype", "bfloat16"))
    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {tok.eos_token_id}
    torch.manual_seed(cfg["data"]["seed"])

    bs = gc["batch_size"]
    for i in tqdm(range(0, len(todo), bs), desc="generate"):
        batch = todo[i : i + bs]
        ids = [to_chat_ids(tok, p["prompt"]) for p in batch]
        enc = tok.pad({"input_ids": ids}, return_tensors="pt").to(model.device)
        t = gc["temperature"]
        gen = model.generate(
            **enc,
            max_new_tokens=gc["max_new_tokens"],
            do_sample=t > 0,
            temperature=t if t > 0 else None,
            top_p=1.0 if t > 0 else None,
            top_k=0 if t > 0 else None,
            pad_token_id=tok.pad_token_id,
        )
        new = gen[:, enc["input_ids"].shape[1] :].tolist()
        rows = []
        for p, pid, resp in zip(batch, ids, new):
            cut = next((k for k, x in enumerate(resp) if x in eos_ids), len(resp))
            resp = resp[:cut]  # drop the stop token and any padding after it
            rows.append({**p, "prompt_ids": pid, "response_ids": resp,
                         "response": tok.decode(resp, skip_special_tokens=True)})
        append_jsonl(path, rows)


# -------------------------------------------------------------------------- score
@torch.no_grad()
def _response_logits(model, prompt_ids: list[int], response_ids: list[int]) -> torch.Tensor:
    """Logits predicting each response token: [len(response), V]."""
    ids = torch.tensor([prompt_ids + response_ids], device=model.device)
    k = len(response_ids) + 1
    logits = model(input_ids=ids, logits_to_keep=k).logits[0]  # last k positions
    return logits[:-1]


@torch.no_grad()
def stage_score(cfg: dict, out: Path) -> None:
    gens = read_jsonl(out / "generations.jsonl")
    path = out / "scores.jsonl"
    done = {r["id"] for r in read_jsonl(path)}
    todo = [g for g in gens if g["id"] not in done and len(g["response_ids"]) > 0]
    if not todo:
        print("[score] nothing to do")
        return

    require_gpu_memory([cfg["teacher"], cfg["student"]])
    tok = load_tokenizer(cfg.get("tokenizer", cfg["teacher"]))
    teacher = load_model(cfg["teacher"], tok, cfg.get("dtype", "bfloat16"))
    student = load_model(cfg["student"], tok, cfg.get("dtype", "bfloat16"))
    check_same_vocab(teacher, student)
    temps = cfg["scoring"]["temperatures"]

    for g in tqdm(todo, desc="score"):
        lt = _response_logits(teacher, g["prompt_ids"], g["response_ids"])
        ls = _response_logits(student, g["prompt_ids"], g["response_ids"]).to(lt.device)
        row = {k: g[k] for k in ("id", "task", "domain", "cpc")}
        row["n_tokens"] = len(g["response_ids"])
        row["alpha"] = {str(t): token_alpha(lt, ls, t).cpu().numpy().round(4).tolist() for t in temps}
        row["teacher_top_p"] = torch.softmax(lt.float(), -1).max(-1).values.cpu().numpy().round(4).tolist()
        row["response_ids"] = g["response_ids"]
        append_jsonl(path, [row])


# ------------------------------------------------------------------------- report
def stage_report(cfg: dict, out: Path) -> dict:
    scores = read_jsonl(out / "scores.jsonl")
    gamma = cfg["scoring"]["gamma"]
    summary: dict = {"teacher": cfg["teacher"], "student": cfg["student"], "gamma": gamma, "tasks": {}}
    for task in sorted({s["task"] for s in scores}):
        rows = [s for s in scores if s["task"] == task]
        entry = {"domain": rows[0]["domain"], "n_seq": len(rows), "n_tokens": sum(r["n_tokens"] for r in rows)}
        for t in cfg["scoring"]["temperatures"]:
            per_seq = [np.array(r["alpha"][str(t)]) for r in rows]
            a = float(np.concatenate(per_seq).mean())
            entry[f"T={t}"] = {
                "alpha": round(a, 4),
                "tokens_per_step_iid": round(expected_tokens_iid(a, gamma), 3),
                "tokens_per_step_empirical": round(float(np.mean([expected_tokens_empirical(x, gamma) for x in per_seq])), 3),
            }
        summary["tasks"][task] = entry

    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [f"Teacher `{cfg['teacher']}`, draft `{cfg['student']}`, gamma = {gamma}", "",
             "| task | domain | seqs | tokens | " + " | ".join(f"alpha T={t} | tok/step T={t}" for t in cfg["scoring"]["temperatures"]) + " |",
             "|---|---|---|---|" + "---|---|" * len(cfg["scoring"]["temperatures"])]
    for task, e in summary["tasks"].items():
        cells = [task, e["domain"], str(e["n_seq"]), str(e["n_tokens"])]
        for t in cfg["scoring"]["temperatures"]:
            cells += [f"{e[f'T={t}']['alpha']:.3f}", f"{e[f'T={t}']['tokens_per_step_empirical']:.2f}"]
        lines.append("| " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    (out / "summary.md").write_text(md + "\n", encoding="utf-8")
    print(md)
    return summary


STAGES = {"data": stage_data, "generate": stage_generate, "score": stage_score, "report": stage_report}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    ap.add_argument("--out-dir", default=None, help="override cfg.out_dir (e.g. a Google Drive path)")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out_dir or cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    for name in (STAGES if args.stage == "all" else [args.stage]):
        t0 = time.time()
        STAGES[name](cfg, out)
        gc.collect()  # release the previous stage's models before the next loads its own
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[{name}] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
