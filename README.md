# specdistill: domain-specialized draft models for speculative decoding

**Question.** When distilling Qwen3-8B into a Qwen3-0.6B *draft model* for speculative decoding on a
specialized domain (patents), which training objective maximizes acceptance, and how many teacher logits
per token do you need to store?

**Why it matters.** With speculative decoding, the output is exactly the large model's; only speed changes.
Speed is set by the acceptance rate

    alpha = sum_x min(p_teacher(x), p_draft(x))   (= 1 - total variation distance)

so a draft that matches the teacher better on a company's real traffic directly makes serving cheaper and
faster.

**Related work.** DistillSpec (Zhou et al., 2023) and Acceptance-Aware Draft Model Training (Xia et al.,
2026, arXiv:2609.24150) train drafts on general-domain data with full logits. This project adds three things:
a niche domain, offline top-k logit storage budgets, and a domain-vs-general traffic trade-off.

Background theory lives in [docs/](docs/README.md). Start with
[speculative decoding and α](docs/01_speculative_decoding.md).

## Data
[HUPD](https://huggingface.co/datasets/HUPD/hupd), the Harvard USPTO Patent Dataset (CC-BY-SA-4.0). It
holds USPTO applications filed 2004–2018 with title, abstract, claims and full description. The pilot uses
the January 2016 sample (~388 MB). The control set is WikiText-103.

## Layout
```
src/specdistill/
  data.py        HUPD streaming (no extraction), patent-level train/eval split, WikiText control
  prompts.py     domain traffic: claims_from_abstract, continue_description (+ continue_wikipedia)
  models.py      model/tokenizer loading, vocab check, tiny-random models for smoke tests
  acceptance.py  exact alpha (greedy + sampling), expected tokens per target step
  pilot.py       resumable stages: data -> generate -> score -> report
configs/         pilot.yaml (Colab L4), smoke.yaml (CPU)
notebooks/       01_pilot.ipynb (Colab)
```

## Running
Local smoke test (CPU, tiny random models):
```
pip install -e ".[dev]"
python -m pytest -q tests
python -m specdistill.pilot --config configs/smoke.yaml
```
Real pilot: open `notebooks/01_pilot.ipynb` in Colab on an L4 (about 1 GPU-hour).

## Roadmap
1. **Pilot** (done, docs/04): baseline alpha of the untrained draft on patent vs general traffic. Hebrew screen (done, docs/05).
2. **Teacher top-k logit extraction** (k ≤ 128) on HUPD train patents and teacher generations.
3. **Objectives** (done, docs/06): CE, forward KL, reverse KL, TV. Reverse KL / TV win under sampling (+0.094 alpha on descriptions).
   **Domain-vs-style control** (done, docs/07): a general-domain draft gets only 18% of the patent draft's gain on claims (56% on descriptions); a 50/50 mixed draft keeps ~95% of both.
4. **Top-k sweep** and handling of the leftover mass, against a full-vocabulary online reference.
5. **Evaluation:** alpha on domain and general traffic, plus wall-clock speedup with assisted generation.
