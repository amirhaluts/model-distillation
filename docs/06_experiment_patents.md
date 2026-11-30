# Full experiment: distilling a patent-domain draft model

**Question.** Distilling Qwen3-0.6B toward Qwen3-8B on patent traffic: how much does it raise speculative-decoding
acceptance, and which objective works best?

**Run:** Colab L4, night of 2026-11-29/30. Config [`configs/experiment_patents.yaml`](../configs/experiment_patents.yaml),
code [`src/specdistill/experiment.py`](../src/specdistill/experiment.py).

## Setup

- **Evaluation:** the same 300 prompts as the pilot ([04](04_pilot_results.md)), 100 each of
  `claims_from_abstract`, `continue_description` and `continue_wikipedia` (an English general-domain control for
  forgetting).
  - The teacher writes fresh responses with pure T = 1 sampling, up to 256 tokens.
  - All drafts are scored on *the same* teacher responses.
- **Training data:**
  - **Prompts:** 1,200 (600 claims + 600 descriptions) from the HUPD **train** split, a patent-level hash split
    with no overlap with evaluation (checked in code).
  - **Responses:** the teacher's own, about 290k response tokens in total.
  - **Teacher logits:** top-64 log-probs per token. Top-k extraction took 4.9 minutes.
- **Training:**
  - full fine-tune of Qwen3-0.6B, fp32 master weights with bf16 autocast
  - 2 epochs, 150 optimizer steps, 16 sequences per step
  - learning rate 2e-5 with cosine schedule
  - about 7.6 minutes per objective on an L4.
- **Objectives** ([`losses.py`](../src/specdistill/losses.py)). All are computed on the teacher's top-64 tokens
  plus one "rest of vocabulary" bucket:
  - `ce`: cross-entropy on the teacher's sampled tokens (sequence-level KD, needs no logits)
  - `fkl`: forward KL(teacher ‖ draft)
  - `rkl`: reverse KL(draft ‖ teacher)
  - `tv`: total variation. Its bucketed form is a lower bound on 1 − α; this is unit-tested.

## Results

### Acceptance α under sampling (T = 1), with change vs the untrained draft

| draft | claims | tok/step | descriptions | tok/step | English Wikipedia (control) | tok/step |
|---|---|---|---|---|---|---|
| base (untrained) | 0.800 | 3.84 | 0.626 | 2.57 | 0.550 | 2.19 |
| ce | 0.865 (+0.065) | 4.45 | 0.704 (+0.078) | 3.04 | 0.594 (+0.044) | 2.37 |
| fkl | 0.867 (+0.066) | 4.46 | 0.705 (+0.079) | 3.05 | 0.587 (+0.037) | 2.33 |
| rkl | 0.868 (+0.068) | 4.47 | **0.720 (+0.094)** | **3.14** | **0.610 (+0.060)** | **2.43** |
| tv | **0.870 (+0.070)** | **4.49** | 0.719 (+0.093) | 3.13 | **0.610 (+0.060)** | **2.44** |

### Greedy acceptance (T = 0)

| draft | claims | descriptions | English Wikipedia |
|---|---|---|---|
| base | 0.820 | 0.660 | 0.577 |
| ce | 0.874 | 0.709 | 0.609 |
| fkl | **0.878** | **0.719** | 0.609 |
| rkl | 0.872 | 0.715 | 0.605 |
| tv | 0.875 | 0.714 | 0.609 |

**Reproducibility check:** the untrained baseline reproduces the pilot (0.800 vs 0.799, 0.626 vs 0.630,
0.550 vs 0.548), even though the teacher responses were freshly sampled.

### Is the objective ranking real? Paired bootstrap

All drafts are scored on the same sequences, so ([`compare.py`](../src/specdistill/compare.py)) resamples the
100 sequences per task 4,000 times and reports the difference in token-weighted α. The bracket is the 95% CI;
* means it excludes zero.

| comparison (T = 1) | claims | descriptions | English Wikipedia |
|---|---|---|---|
| rkl − ce | +0.003 [+0.002, +0.005] * | **+0.016 [+0.014, +0.018] *** | **+0.016 [+0.014, +0.018] *** |
| tv − ce | +0.005 [+0.003, +0.007] * | **+0.015 [+0.013, +0.017] *** | **+0.016 [+0.015, +0.018] *** |
| fkl − ce | +0.001 [+0.001, +0.002] * | +0.001 [−0.001, +0.002] | −0.007 [−0.008, −0.006] * |

| comparison (T = 0, greedy) | claims | descriptions | English Wikipedia |
|---|---|---|---|
| rkl − ce | −0.002 [−0.004, +0.001] | +0.006 [+0.002, +0.010] * | −0.004 [−0.008, +0.000] |
| tv − ce | +0.001 [−0.001, +0.004] | +0.005 [+0.001, +0.010] * | −0.000 [−0.005, +0.004] |
| fkl − ce | +0.005 [+0.002, +0.007] * | +0.010 [+0.006, +0.013] * | −0.000 [−0.003, +0.003] |

These intervals cover the *evaluation sample* only. Each objective was trained once (one seed), so
training-run variance isn't included.

## Findings

1. **Distillation works, and the gain is large for about 30 minutes of total compute.** With the best objective:

   | task | tokens per teacher pass | throughput | est. speedup (c = 0.15) |
   |---|---|---|---|
   | descriptions | 2.57 → 3.14 | +22% | 1.47× → 1.79× |
   | claims | 3.84 → 4.49 | +17% | 2.19× → 2.57× |

2. **The mode-seeking objectives win under sampling.** Reverse KL and TV beat both forward KL and plain
   cross-entropy by about 0.016 α on descriptions and on the English control. They tie each other. This matches
   the theory ([01 §6](01_speculative_decoding.md)): α = Σ min(p, q) punishes draft mass where the teacher has
   little, which is what reverse KL and TV penalize directly. It also matches Xia et al. (2026), who found TV-based
   losses best under sampling.
3. **Under greedy verification the ranking changes.** All objectives are within about 0.01, and forward KL is
   marginally best. Greedy acceptance only needs the draft's argmax to match, and forward KL is good at getting
   the top token right. **So the right objective depends on how the draft will be deployed.**
4. **Storing logits barely beats storing text unless you use them in a mode-seeking way.** Forward KL on
   top-64 logits ≈ cross-entropy on the teacher's sampled text. All of the "logits are worth storing" gain comes
   from reverse KL / TV.
5. **No forgetting; general text improves too.** English Wikipedia α rose by 0.04–0.06 even though the draft
   never saw general-domain training data. Part of what distillation teaches is therefore *the teacher's general
   style* (chat-response phrasing, punctuation and formatting habits), not patent knowledge. That's good news
   for deployment, but it means **some of the patent gain may not be domain-specific** (see next steps).

## Caveats

- One training seed per objective, 100 evaluation sequences per task, 256-token responses.
- α is computed exactly, but the speedups are estimates from tokens per step with c = 0.15. Wall-clock speedup
  wasn't measured.
- The trained drafts weren't kept: they lived on the Colab disk, which is deleted when the runtime ends. Rerun
  with `USE_DRIVE = True` (or copy them to Drive) to keep checkpoints. A full rerun takes about 2 hours on an L4.
- Pure T = 1 sampling. Deployments that use top-p / top-k would need α on those modified distributions.

## Next steps (in order of value)

1. **Domain-vs-style control.** Distill a draft on *general-domain* teacher responses with the same budget, and
   compare its patent α. This separates the patent-specific gain from generic teacher alignment, which is the
   key question for the "domain-specialized draft" story. **Done, see [07](07_domain_vs_style.md):** most of the patent gain is
   domain-specific (about 80% on claims).
2. **Top-k sweep** (k = 1, 4, 16, 64) with TV / reverse KL. Stored data is already top-64, so it's cheap to
   rerun only the train and eval stages. This answers the original storage question.
3. **More data and seeds:** 3 seeds, plus 2× and 4× training data, to see whether gains saturate.
4. **Measure wall-clock speedup** with HF assisted generation, base draft vs best draft.

## Compute used

About 2 hours of L4 time for this experiment (generation 35 minutes, top-k 5, training 31, evaluation 8, plus
model downloads). Including the pilot and the Hebrew screen, the total tonight is roughly 15 Colab compute units.
For the exact figure, check Colab's *View resources* panel.
