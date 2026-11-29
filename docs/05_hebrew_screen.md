# Hebrew screen: is Hebrew a better domain than patents?

**Setup.** This is the same protocol as the pilot ([04](04_pilot_results.md)).
- **Models and run:** target Qwen3-8B, untrained draft Qwen3-0.6B, Colab L4, 2026-11-29.
- **Hebrew Wikipedia (`continue_wikipedia_he`):** 100 articles from one shard of the November 2023 dump. The model is asked, in Hebrew, to continue the text.
- **Knesset (`continue_knesset`):** 100 passages from plenary transcripts in the
  [Knesset Corpus](https://huggingface.co/datasets/HaifaCLGroup/KnessetCorpus) (University of Haifa, CC-BY-SA-4.0),
  formatted as speaker turns. The model is asked, in Hebrew, to continue the transcript.
- **Generation:** the teacher responds with pure T = 1 sampling, up to 256 tokens.

## Numbers

| task | α (greedy) | tok/step (greedy) | α (T=1) | tok/step (T=1) |
|---|---|---|---|---|
| continue_knesset | 0.476 | 2.12 | 0.507 | 2.17 |
| continue_wikipedia_he | 0.447 | 1.94 | 0.479 | 2.00 |
| *pilot: continue_wikipedia (English)* | 0.578 | 2.28 | 0.548 | 2.17 |
| *pilot: continue_description (patents)* | 0.661 | 2.78 | 0.630 | 2.60 |

α by teacher confidence at T = 1. Each cell gives the share of tokens / mean α:

| task | top-p < 0.5 | 0.5–0.9 | 0.9–0.99 | ≥ 0.99 |
|---|---|---|---|---|
| continue_knesset | **49.5%** / 0.415 | 23.8% / 0.424 | 9.7% / 0.547 | 17.0% / 0.869 |
| continue_wikipedia_he | **47.1%** / 0.400 | 25.2% / 0.393 | 11.1% / 0.494 | 16.6% / 0.825 |
| *English Wikipedia (pilot)* | 10.5% / 0.318 | 31.4% / 0.384 | 18.8% / 0.444 | 39.3% / 0.790 |

α by position: Knesset 0.456 → 0.493 → 0.533 and Hebrew Wikipedia 0.437 → 0.469 → 0.500, for tokens
0–32, 32–128 and 128+.

## What it shows

1. **Hebrew acceptance is the lowest we've measured** (0.48–0.51, against 0.55–0.80 in English).
2. **But the reason is mostly the teacher, not the draft.** Half of all Hebrew tokens have a teacher top-token
   probability below 0.5, against 10% for English Wikipedia. Where the teacher *is* confident (≥ 0.99), the
   draft does as well as or better than in English (0.83–0.87 vs 0.79).
3. **The teacher's Hebrew isn't credible.** Reading the five samples per task, Qwen3-8B's continuations are
   largely broken:
   - Cyrillic, Chinese and Spanish fragments appear mid-sentence.
   - Sentences are ungrammatical or meaningless.
   - Some outputs fall into repetition loops; one Knesset sample repeats the same meta-sentence eight times.
   - One reply breaks off in English, saying it can't continue.

   A small part of this is the pure T = 1 sampling with no top-p / top-k. The scale of it shows Qwen3-8B
   isn't a usable Hebrew model.

## Decision

Hebrew is **not** a good domain *with this teacher*. The core premise of the use case is a company
serving a good large model and wanting it faster. Nobody would serve this teacher for Hebrew, and much of
the "acceptance gap" is the teacher's own uncertainty in a language it handles poorly. The full experiment
therefore runs on patents ([06](06_experiment_patents.md)).

**How Hebrew could be revisited:** use a teacher/draft pair with strong Hebrew and a shared tokenizer
(for example a Hebrew-adapted family such as DictaLM, if a small and a large model share a vocabulary), or
use recommended sampling settings (T ≈ 0.7, top-p 0.8) and measure α on those modified distributions.
