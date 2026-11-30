"""Paired bootstrap over evaluation sequences: is draft A's acceptance really
higher than draft B's? All drafts are scored on the same teacher responses, so we
resample sequences jointly and compare token-weighted mean alpha.

  python -m specdistill.compare --out-dir runs/experiment_patents [--temperature 1.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(run_dir: Path, t: str) -> dict[str, dict[str, tuple[float, int]]]:
    """task -> id -> (sum of alpha, n tokens)"""
    out: dict[str, dict[str, tuple[float, int]]] = {}
    for line in (run_dir / "scores.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            a = r["alpha"][t]
            out.setdefault(r["task"], {})[r["id"]] = (float(np.sum(a)), len(a))
    return out


def paired_ci(a: dict, b: dict, iters: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    ids = sorted(set(a) & set(b))
    sa = np.array([a[i][0] for i in ids]); sb = np.array([b[i][0] for i in ids]); n = np.array([a[i][1] for i in ids])
    point = sa.sum() / n.sum() - sb.sum() / n.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(iters, len(ids)))
    diffs = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--temperature", default="1.0")
    ap.add_argument("--pairs", default=None,
                    help="comma-separated a:b pairs (a - b); default: every draft vs base, and vs ce if present")
    args = ap.parse_args(argv)
    runs = {p.name: _load(p, args.temperature) for p in sorted(Path(args.out_dir, "eval_runs").iterdir())
            if (p / "scores.jsonl").exists()}
    if args.pairs:
        pairs = [tuple(p.split(":")) for p in args.pairs.split(",")]
    else:
        pairs = [(n, "base") for n in runs if n != "base"]
        if "ce" in runs:
            pairs += [(n, "ce") for n in runs if n not in ("base", "ce")]
    print(f"paired bootstrap (sequences resampled), delta alpha at T={args.temperature}, 95% CI")
    for task in sorted(runs["base"]):
        print(f"\n{task}")
        for x, y in pairs:
            d, lo, hi = paired_ci(runs[x][task], runs[y][task])
            sig = "*" if lo > 0 or hi < 0 else " "
            print(f"  {x:>7} - {y:<7} {d:+.4f}  [{lo:+.4f}, {hi:+.4f}] {sig}")


if __name__ == "__main__":
    main()
