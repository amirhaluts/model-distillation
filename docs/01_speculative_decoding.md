# Speculative decoding and the acceptance rate α

This note covers the theory behind speculative decoding that this project relies on. It follows
Leviathan, Kalman & Matias, *Fast Inference from Transformers via Speculative Decoding* (ICML 2023,
[arXiv:2211.17192](https://arxiv.org/abs/2211.17192)), and the concurrent Chen et al., *Accelerating Large
Language Model Decoding with Speculative Sampling* (2023, [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)).

Notation used throughout:

| Symbol | Meaning |
|---|---|
| $p$ | target (teacher) next-token distribution, here Qwen3-8B |
| $q$ | draft (student) next-token distribution, here Qwen3-0.6B |
| $\gamma$ | number of draft tokens proposed per verification step |
| $c$ | cost of one draft forward pass relative to one target forward pass |
| $\alpha$ | probability that one draft token is accepted |

All distributions are conditioned on the same prefix and taken at the same sampling temperature $T$.

---

## 1. Why it works: verification is cheaper than generation

Autoregressive decoding with a large model produces one token per forward pass. At small batch sizes that
pass is **memory-bandwidth bound**: most of its time goes to reading the weights, not computing. Scoring
$\gamma + 1$ positions in one pass therefore costs about the same as scoring one.

Speculative decoding exploits this:

1. The draft autoregressively samples $\gamma$ tokens $x_1, \dots, x_\gamma \sim q$, which is cheap.
2. The target runs **one** forward pass over the prefix plus all $\gamma$ drafts, which gives
   $p(\cdot \mid \text{prefix}, x_{<i})$ for every $i = 1, \dots, \gamma + 1$.
3. Drafts are verified left to right with the rule in §2. At the first rejection, a corrected token is
   sampled and the remaining drafts are discarded. If all $\gamma$ are accepted, the target's
   distribution at position $\gamma + 1$ supplies one extra token for free.

Each target pass yields between $1$ and $\gamma + 1$ tokens.

## 2. The acceptance rule and why the output is exact

For a draft token $x \sim q$:

$$
\text{accept } x \text{ with probability } \min\!\left(1, \frac{p(x)}{q(x)}\right).
$$

On rejection, sample a replacement from the **residual distribution**

$$
r(x) = \frac{\max\big(0,\; p(x) - q(x)\big)}{\sum_{x'} \max\big(0,\; p(x') - q(x')\big)}.
$$

**Claim.** The emitted token is distributed exactly according to $p$.

**Proof.** Let $\alpha = \sum_x \min(p(x), q(x))$ (derived in §3). Note that
$\sum_x \max(0, p(x) - q(x)) = 1 - \alpha$. Then

$$
\begin{aligned}
P(\text{emit } x)
&= \underbrace{q(x)\min\!\left(1, \tfrac{p(x)}{q(x)}\right)}_{\text{proposed and accepted}}
 + \underbrace{(1-\alpha)\, r(x)}_{\text{rejected, then resampled}} \\
&= \min(p(x), q(x)) + \max(0,\, p(x) - q(x)) \\
&= p(x). \qquad \blacksquare
\end{aligned}
$$

**Consequence.** Speculative decoding is **lossless**: a bad draft can only cost speed, never quality.
That's why this project can evaluate drafts on speed metrics alone.

## 3. The acceptance rate α

Averaging the acceptance probability over the draft's proposal:

$$
\alpha \;=\; \sum_x q(x)\, \min\!\left(1, \frac{p(x)}{q(x)}\right) \;=\; \sum_x \min\big(p(x), q(x)\big)
\;=\; 1 - \mathrm{TV}(p, q),
$$

where $\mathrm{TV}(p, q) = \tfrac12 \sum_x |p(x) - q(x)|$ is the total variation distance.

**Geometric reading:** overlay the two histograms over the vocabulary. α is the area of their overlap.
Identical distributions give $\alpha = 1$; distributions with no tokens in common give $\alpha = 0$.

### Worked example
Prefix: *"The appeal is therefore"*. The probabilities are illustrative.

| token | $p$ (teacher) | $q$ (draft, before) | $\min$ | $q$ (draft, after distillation) | $\min$ |
|---|---|---|---|---|---|
| " dismissed" | 0.48 | 0.20 | 0.20 | 0.42 | 0.42 |
| " allowed" | 0.27 | 0.05 | 0.05 | 0.22 | 0.22 |
| " rejected" | 0.12 | 0.02 | 0.02 | 0.10 | 0.10 |
| " granted" | 0.06 | 0.01 | 0.01 | 0.05 | 0.05 |
| " denied" | 0.03 | 0.01 | 0.01 | 0.03 | 0.03 |
| generic (" a", " not", " the", …) | ≈0.004 | 0.24 | ≈0.004 | 0.05 | ≈0.004 |
| **α** | | | **≈ 0.30** | | **≈ 0.82** |

The untrained draft spends a quarter of its probability on tokens the teacher almost never chooses. Those
proposals are nearly always rejected.

**α is not "probability of guessing the right token".** The teacher itself would emit " allowed" 27% of the
time. α measures whether the draft is *distributed* like the teacher, not whether it matches one reference
token.

### Greedy verification ($T = 0$)
With greedy decoding, both models emit their argmax and acceptance is binary:

$$
\alpha_{\text{greedy}} = \mathbb{1}\!\left[\arg\max_x p(x) = \arg\max_x q(x)\right].
$$

In the example above this is $1$ even for the untrained draft, since both rank " dismissed" first. Greedy α
is typically higher and less sensitive to the shape of the distribution. The sampling α ($T > 0$) is the
stricter test.

## 4. From α to tokens per step

Assume each draft token is accepted independently with probability α (the i.i.d. assumption of Leviathan
et al.). Let $N$ be the number of accepted drafts before the first rejection, capped at $\gamma$. Each target
pass emits $N + 1$ tokens: the accepted drafts plus either the corrected token or the bonus token. Since
$P(N \ge i) = \alpha^i$,

$$
\mathbb{E}[\text{tokens per target pass}] \;=\; \sum_{i=0}^{\gamma} \alpha^i \;=\; \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}.
$$

Limits: $\alpha = 0 \Rightarrow 1$ (plain decoding), and $\alpha \to 1 \Rightarrow \gamma + 1$.

### Empirical version (what `acceptance.py` computes)
α varies a lot along a sequence. It's near 1 on boilerplate ("according to claim", "wherein said"),
punctuation and word-piece continuations, and low on content decisions. Given per-position values
$\alpha_t$, a verification window starting at position $s$ yields

$$
1 + \sum_{i=1}^{\gamma} \prod_{j=0}^{i-1} \alpha_{s+j}
$$

tokens in expectation. We average this over all start positions $s$. Runs of consecutive high α are worth
more than the same mean α spread out, and this version captures that.

## 5. From tokens per step to wall-clock speedup

One step costs $\gamma$ draft passes plus one target pass, i.e. $1 + \gamma c$ in units of a target pass.
The expected speedup over plain decoding is

$$
\text{speedup} \;\approx\; \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(1 + \gamma c)}.
$$

$c$ is not the parameter ratio. Small models use the GPU less efficiently, so a 0.6B draft for an 8B target
typically has $c \approx 0.1$–$0.2$. With $\gamma = 5$ and $c = 0.15$:

| α | tokens per step | speedup |
|---|---|---|
| 0.30 | 1.43 | **0.82×, slower than plain decoding** |
| 0.50 | 1.97 | 1.13× |
| 0.60 | 2.38 | 1.36× |
| 0.70 | 2.94 | 1.68× |
| 0.80 | 3.69 | **2.11×** |
| 0.90 | 4.69 | 2.68× |

Two lessons:
- Gains from improving α grow faster than linearly: a draft at α = 0.3 is a net loss, while α = 0.8
  doubles throughput.
- The optimal $\gamma$ grows with α. A better draft justifies speculating further ahead; see Leviathan et
  al., §3.

## 6. What this means for distillation

The draft is a free choice: any $q$ keeps the output exact, and only α changes. Training a draft is therefore
an optimization problem with a clear target, **maximizing α on the traffic the system actually serves**.
The candidate losses relate to α differently:

| Loss | Relation to α |
|---|---|
| Total variation $\mathrm{TV}(p, q)$ | Exactly $1 - \alpha$, so minimizing TV maximizes α directly |
| Forward KL $\mathrm{KL}(p \,\Vert\, q)$ | Indirect. Pinsker's inequality gives $\mathrm{TV} \le \sqrt{\mathrm{KL}/2}$, but KL also spends capacity on tail differences that barely affect α |
| Reverse KL $\mathrm{KL}(q \,\Vert\, p)$ | Penalizes draft mass where $p$ is small (the "generic tokens" problem above); may under-cover the teacher's alternatives |
| Cross-entropy on text | Matches only the sampled token, not the teacher's distribution |

**Why top-k teacher logits may suffice.** $\min(p, q)$ is dominated by tokens where $p$ is large. If the
teacher's top-$k$ tokens hold most of its probability, a loss computed on the top-$k$ alone may lose
little α. The project's top-k sweep tests this.

**Which text α is measured on.** In deployment the prefix at each position is the *target's* own output,
because speculative decoding emits exactly the target's distribution. α must therefore be evaluated on
**teacher-generated** continuations of realistic prompts, not on raw corpus text. The pilot does this.

## 7. Caveats

- **Independence.** The closed-form $\mathbb{E}[\text{tokens}]$ assumes i.i.d. acceptance; the empirical
  version in §4 relaxes it.
- **Sampling modifiers.** The guarantee in §2 holds for any $p$ and $q$, so top-k or top-p sampling is
  allowed. α must then be computed on the *modified* distributions. The pilot uses pure temperature
  sampling.
- **Greedy α in the pilot.** It is scored on text the teacher generated by *sampling*, so it only
  approximates a fully greedy deployment, where the teacher's text would also be greedy.
- **Tree speculation.** Methods that verify a tree of candidate continuations (SpecInfer, EAGLE, Medusa)
  accept more tokens per step. This project uses the chain form above, which is enough to compare drafts.
