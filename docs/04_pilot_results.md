# Pilot results: baseline acceptance of the untrained draft

**Setup.** Target Qwen3-8B (bf16), draft Qwen3-0.6B (bf16, untrained), on a Colab L4, 2026-11-29.
- **Prompts:** 100 per task. The patent tasks use HUPD Jan-2016 eval-split patents; the control uses WikiText-103 articles.
- **Responses:** the teacher's own continuations, pure temperature sampling at T = 1, up to 256 tokens.
- **Metrics:** exact per-token α (see [01](01_speculative_decoding.md)). Expected tokens per target step is the empirical version with γ = 5.
- **Compute:** about 25 minutes of L4 time (generation 12.4 min, scoring 1.7 min, the rest model downloads).

## Headline

| task | domain | tokens | α (greedy) | tok/step (greedy) | α (T=1) | tok/step (T=1) | est. speedup (T=1, c=0.15) |
|---|---|---|---|---|---|---|---|
| claims_from_abstract | patent | 25,600 | 0.814 | 3.95 | 0.799 | 3.83 | 2.19× |
| continue_description | patent | 21,957 | 0.661 | 2.78 | 0.630 | 2.60 | 1.49× |
| continue_wikipedia | general | 18,822 | 0.578 | 2.28 | 0.548 | 2.17 | 1.24× |

The speedup column is tokens/step ÷ (1 + γc), with c = 0.15; see §5 of [01](01_speculative_decoding.md).

**The starting hypothesis is refuted.** We expected the generic small draft to do *worse* on patent traffic than
on general text. It does **better**. Claims are the easiest traffic, and Wikipedia continuation is the hardest.

## Why: the composition of tokens

α at T = 1, split by how confident the teacher is (its top-token probability). Each cell gives the share of
tokens / mean α in that bin.

| task | top-p < 0.5 | 0.5–0.9 | 0.9–0.99 | ≥ 0.99 |
|---|---|---|---|---|
| claims_from_abstract | 4.5% / 0.404 | 17.2% / 0.510 | 12.9% / 0.648 | **65.4%** / 0.931 |
| continue_description | 8.2% / 0.399 | 30.0% / 0.456 | 18.4% / 0.514 | **43.5%** / 0.842 |
| continue_wikipedia | 10.5% / 0.318 | 31.4% / 0.384 | 18.8% / 0.444 | **39.3%** / 0.790 |

Two effects together explain the ranking:

1. **Patent text has more near-deterministic tokens.** In claims, 65% of tokens have a teacher top-token
   probability ≥ 0.99, against 39% for Wikipedia. That's claim boilerplate: "The method of claim 1, wherein…".
2. **Within every confidence bin, patent α is still higher than Wikipedia α.** The draft isn't just lucky in
   its token mix; it also follows patent phrasing better at equal teacher confidence.

## Where the draft loses acceptance

- **Teacher-certain tokens leak more than expected.** When the teacher is ≥ 99% sure, α is only 0.93, 0.84
  and 0.79 for the three tasks. On description text, the draft wastes about 16% of its probability exactly
  where the answer is essentially fixed. This should be the cheapest gain for distillation: the draft needs
  to become *sharper* where the teacher is sharp.
- **Uncertain tokens are poor everywhere** (α 0.3–0.5). They're a small share of claims but a large share of
  descriptions and Wikipedia.
- **Openings are hard for open-ended continuation.** On Wikipedia, α is 0.46 over the first 32 tokens and 0.59
  after token 128. Claims are flat (0.81 → 0.79).

| task | tokens 0–32 | 32–128 | 128–end |
|---|---|---|---|
| claims_from_abstract | 0.812 | 0.805 | 0.790 |
| continue_description | 0.556 | 0.633 | 0.652 |
| continue_wikipedia | 0.462 | 0.551 | 0.589 |

- **No patent class is especially hard.** By CPC section, α is 0.77–0.82 for claims and 0.60–0.65 for
  descriptions, with no outliers. Technology area matters much less than the *kind* of text: claims vs
  description.

## What this means for the project

- **There's real headroom on patent traffic, but its shape differs from the original story.** The project
  isn't "fix a draft that fails on the domain"; it's "push an already-decent draft further on the domain".
  Lifting description α from 0.63 to 0.80 would take tokens/step from about 2.6 to 3.7, roughly 40% more
  throughput. Claims have less room (0.80 → maybe 0.90).
- **The near-deterministic bin is the clearest target.** This is a reason to include **reverse KL** and
  **TV** objectives, which punish the draft for spreading probability where the teacher is sure. It also
  suggests that **small top-k** may suffice for much of the gain: when the teacher's mass sits on one token,
  k = 1–4 captures nearly all of it.
- **The general-traffic control is the weak spot to protect.** The draft starts at 0.55 on Wikipedia;
  domain distillation must not push that lower. That's the "forgetting" measurement.
- **Descriptions are the main evaluation target,** with claims as a second, near-saturated task.

## Caveats

- n = 100 per task, and claims always hit the 256-token cap, so long-claim behaviour beyond 256 tokens is untested.
- Greedy α is scored on sampled teacher text, so it only approximates greedy deployment (§7 of [01](01_speculative_decoding.md)).
- The speedups assume c = 0.15. Measured wall-clock speedups come later.
- Pure T = 1 sampling. Deployments that use top-p or top-k would see different absolute α.

Raw outputs (`prompts.jsonl`, `generations.jsonl`, `scores.jsonl`, `summary.md`) are in Google Drive under
`MyDrive/specdistill/runs/pilot/`. Rerun the breakdown with `python -m specdistill.analyze --out-dir <dir>`.
