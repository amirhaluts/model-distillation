# Domain-vs-style control: is the patent gain really about patents?

**Question.** In [06](06_experiment_patents.md), a draft distilled on patent traffic also improved on English
Wikipedia (+0.06 α), although it never saw general text. So part of what distillation teaches is generic: the
teacher's chat-response style. How much of the *patent* gain is like that? If a draft distilled on general
traffic did just as well on patents, "domain-specialized drafts" would be the wrong story.

**Run:** Colab L4, 2026-11-30. Config [`configs/experiment_control.yaml`](../configs/experiment_control.yaml).

## Setup

- **Evaluation:** the same 300 prompts as [04](04_pilot_results.md) and [06](06_experiment_patents.md), 100 each:
  - `claims_from_abstract`: draft claims from a patent abstract
  - `continue_description`: continue a patent description
  - `continue_wikipedia`: continue an English Wikipedia article

  The teacher writes fresh T = 1 responses (up to 256 tokens). Every draft is scored on those same responses.
- **Drafts.** Three are trained with the same recipe as 06: TV loss on top-64 teacher log-probs, 1,200
  sequences, 2 epochs, 150 steps, about 7.5 minutes each on an L4.

  | draft | training prompts | response tokens |
  |---|---|---|
  | **patent** | 600 `claims_from_abstract` + 600 `continue_description` (HUPD train split) | 279k |
  | **general** | 600 `answer_instruction` ([Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) instructions; context cut to 300 words) + 600 `continue_wikipedia` (WikiText-103 *train* split, no shared articles with eval) | 232k |
  | **mixed** | half of each set: 300 per task | ≈ 255k |

  - **Task mix:** the general set copies the patent set's shape, one "write from an instruction" task and one
    "continue this text" task, but contains no patents.
  - **Response tokens:** the teacher's responses to general prompts are a little shorter, so the general draft saw
    17% fewer response tokens. It had the same number of sequences and steps.
  - **English Wikipedia** is *in-domain* for the general draft, so on that task it is the specialist.

## Results

### Acceptance α under sampling (T = 1), with change vs the untrained draft, and tokens per teacher pass (γ = 5)

| draft | claims | tok/step | descriptions | tok/step | English Wikipedia | tok/step |
|---|---|---|---|---|---|---|
| base (untrained) | 0.799 | 3.83 | 0.630 | 2.60 | 0.548 | 2.17 |
| general | 0.811 (+0.012) | 3.93 | 0.681 (+0.051) | 2.87 | **0.629 (+0.082)** | **2.53** |
| patent | **0.867 (+0.068)** | **4.45** | **0.721 (+0.091)** | **3.17** | 0.610 (+0.063) | 2.44 |
| mixed | 0.863 (+0.064) | 4.42 | 0.717 (+0.087) | 3.14 | 0.626 (+0.078) | 2.51 |

### Greedy acceptance (T = 0)

| draft | claims | descriptions | English Wikipedia |
|---|---|---|---|
| base | 0.814 | 0.661 | 0.577 |
| general | 0.813 | 0.674 | **0.629** |
| patent | **0.870** | **0.714** | 0.612 |
| mixed | 0.865 | 0.713 | 0.625 |

### Paired bootstrap (100 sequences per task resampled 4,000×; 95% CI; * = excludes zero)

| comparison | claims T=1 | descriptions T=1 | Wikipedia T=1 | claims T=0 | descriptions T=0 | Wikipedia T=0 |
|---|---|---|---|---|---|---|
| general − base | +0.012 * | +0.051 * | +0.082 * | −0.001 | +0.013 * | +0.051 * |
| patent − base | +0.068 * | +0.091 * | +0.063 * | +0.056 * | +0.053 * | +0.034 * |
| general − patent | **−0.056 [−0.059, −0.053] *** | **−0.040 [−0.044, −0.036] *** | +0.019 * | −0.057 * | −0.040 * | +0.017 * |
| mixed − patent | −0.004 [−0.005, −0.003] * | −0.004 [−0.006, −0.002] * | +0.016 * | −0.006 * | −0.002 | +0.014 * |
| mixed − general | +0.052 * | +0.036 * | −0.003 [−0.005, −0.001] * | +0.052 * | +0.038 * | −0.003 |

**Replication check:** the patent draft here was retrained from scratch on freshly sampled teacher responses, and
scored on freshly sampled evaluation responses. It reproduces the TV draft from 06 within 0.003 on every task:
claims 0.867 vs 0.870, descriptions 0.721 vs 0.719, Wikipedia 0.610 vs 0.610.

## Findings

1. **Most of the patent gain is domain-specific, and how much depends on the task.** Share of the patent draft's
   gain that the general draft also gets:

   | task | sampling (T = 1) | greedy (T = 0) |
   |---|---|---|
   | claims | 18% (+0.012 of +0.068) | ≈ 0% |
   | descriptions | 56% (+0.051 of +0.091) | 24% |

   Claim drafting is a patent-specific *format*: numbered claims, "wherein", "according to claim 1". A draft
   learns it only from patent traffic. Continuing a description is closer to generic continuation, so about half
   of that gain transfers from general text, at least under sampling.
2. **The generic part is real, and it shows up as calibration rather than as getting the top token right.**
   Under greedy decoding the general draft gains nothing on claims and little on descriptions. Under sampling it
   gains much more (+0.051 on descriptions). So what transfers across domains is mostly *distribution shape*:
   how peaked or flat the teacher's next-token distribution is, its entropy, its chat style. That raises
   Σ min(p, q) without changing the argmax.
3. **A mixed draft is almost free insurance.** With half the patent data, the mixed draft keeps 94–96% of the
   patent gain on patent tasks (−0.004 α) and 95% of the general draft's gain on Wikipedia (−0.003 α). One draft
   serving both kinds of traffic loses less than 0.005 α anywhere. That is the configuration to deploy when
   traffic isn't purely one domain.
4. **Specialization works in both directions.** On its own domain each specialist beats the other: the patent
   draft by 0.04–0.06 on patents, the general draft by 0.02 on Wikipedia. The asymmetry matches finding 1:
   general text is "closer" to what the teacher does anyway than claim drafting is.

**Bottom line for the use case.** "Domain-specialized draft" holds up. On the most patent-specific task, about
80% of the acceleration gain needs patent traffic. With a mixed training set you give up almost nothing on
general traffic.

## Caveats

- One training seed per draft. But the patent draft reproduced 06 within 0.003 using fresh training and
  evaluation samples, so training-run variance looks small next to the effects here (0.04–0.06).
- The general draft saw 17% fewer response tokens. That's too small to explain a 0.056 gap on claims: in 06 the
  whole patent training set was worth 0.068. Still, it slightly favours the patent draft.
- "General" here means Dolly instructions plus Wikipedia continuation. A broader chat mix (code, dialogue,
  multilingual) could transfer differently.
- As before, trained drafts weren't saved (no Drive), and speedups are estimated from tokens per step, not
  measured wall-clock.

## Compute

About 2.5 hours of L4 time, roughly 12 Colab units:
- evaluation generation 13 minutes
- training-set generation 45 + 45 minutes
- top-k extraction about 10 minutes
- training 3 × 7.5 minutes
- evaluation 6 minutes

One out-of-memory crash, on long Dolly contexts, cost about 25 minutes of an idle runtime before the resume.
