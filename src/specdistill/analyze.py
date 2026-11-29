"""Breakdown of pilot acceptance: where does the untrained draft lose?

  python -m specdistill.analyze --out-dir runs/pilot [--temperature 1.0]

Prints alpha by task split by teacher confidence (max teacher prob), by position
in the response, and, for patent tasks, by CPC section (A..H, Y).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CONF_BINS = [(0.0, 0.5), (0.5, 0.9), (0.9, 0.99), (0.99, 1.01)]
POS_BINS = [(0, 32), (32, 128), (128, 10**9)]
CPC_NAMES = {
    "A": "human necessities", "B": "operations/transport", "C": "chemistry/metallurgy",
    "D": "textiles/paper", "E": "construction", "F": "mech. eng./lighting/heating",
    "G": "physics/computing", "H": "electricity", "Y": "cross-sectional",
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--temperature", default="1.0")
    ap.add_argument("--samples", type=int, default=0, help="also write N teacher responses per task to samples.md")
    args = ap.parse_args(argv)
    t = args.temperature
    rows = [json.loads(l) for l in Path(args.out_dir, "scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    print(f"alpha at T={t} by teacher confidence (share of tokens / mean alpha)")
    header = " | ".join(f"top_p {lo:.2f}-{min(hi, 1):.2f}" for lo, hi in CONF_BINS)
    print(f"{'task':22s} | {header}")
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        a = np.concatenate([r["alpha"][t] for r in rs])
        c = np.concatenate([r["teacher_top_p"] for r in rs])
        cells = []
        for lo, hi in CONF_BINS:
            m = (c >= lo) & (c < hi)
            cells.append(f"{m.mean():5.1%} / {a[m].mean():.3f}" if m.any() else "   -   ")
        print(f"{task:22s} | " + " | ".join(f"{x:>17s}" for x in cells))

    print(f"\nalpha at T={t} by position in response")
    print(f"{'task':22s} | " + " | ".join(f"tok {lo}-{hi if hi < 10**9 else 'end'}" for lo, hi in POS_BINS))
    for task in sorted({r["task"] for r in rows}):
        rs = [r for r in rows if r["task"] == task]
        cells = []
        for lo, hi in POS_BINS:
            vals = np.concatenate([np.asarray(r["alpha"][t][lo:hi]) for r in rs])
            cells.append(f"{vals.mean():.3f}" if len(vals) else "-")
        print(f"{task:22s} | " + " | ".join(f"{x:>11s}" for x in cells))

    print(f"\nalpha at T={t} by CPC section (patent tasks, mean over sequences)")
    by = defaultdict(list)
    for r in rows:
        if r["domain"] == "patent":
            by[(r["task"], (r.get("cpc") or "?")[:1])].append(float(np.mean(r["alpha"][t])))
    for (task, sec), vals in sorted(by.items()):
        print(f"{task:22s} {sec} {CPC_NAMES.get(sec, '?'):28s} n={len(vals):3d}  alpha={np.mean(vals):.3f}")

    if args.samples:
        write_samples(Path(args.out_dir), rows, args.samples, t)


def write_samples(out: Path, scores: list[dict], k: int, t: str) -> None:
    """Teacher responses (with each sequence's mean alpha) for a human to read."""
    alpha = {r["id"]: float(np.mean(r["alpha"][t])) for r in scores}
    gens = [json.loads(l) for l in (out / "generations.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    nl = "\n"
    parts = [f"# Teacher samples ({k} per task, mean alpha at T={t}){nl}"]
    for task in sorted({g["task"] for g in gens}):
        parts.append(f"{nl}## {task}{nl}")
        for g in [g for g in gens if g["task"] == task][:k]:
            tail = g["prompt"][-400:].replace(nl, nl + "> ")
            a = alpha.get(g["id"], float("nan"))
            parts.append(
                f"{nl}### {g['id']} (alpha {a:.3f}){nl}{nl}**Prompt (last 400 chars):**{nl}{nl}> ...{tail}"
                f"{nl}{nl}**Teacher response:**{nl}{nl}{g['response']}{nl}"
            )
    (out / "samples.md").write_text("".join(parts), encoding="utf-8")
    print(f"{nl}wrote {out / 'samples.md'}")


if __name__ == "__main__":
    main()
