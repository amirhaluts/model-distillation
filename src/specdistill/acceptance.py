"""Exact speculative-decoding acceptance statistics.

For speculative sampling at temperature T, a draft token is accepted with
probability min(1, p(x)/q(x)); averaged over the draft's proposals that gives

    alpha = sum_x min(p(x), q(x)) = 1 - TV(p, q)

where p is the target (teacher) and q the draft (student), both at temperature T.
For greedy verification (T = 0) the draft token is accepted iff both argmaxes agree.
"""

from __future__ import annotations

import numpy as np
import torch


def token_alpha(teacher_logits: torch.Tensor, student_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Per-position acceptance probability. logits: [..., V] -> [...]."""
    if teacher_logits.shape != student_logits.shape:
        raise ValueError(f"shape mismatch {teacher_logits.shape} vs {student_logits.shape}")
    if temperature == 0:
        return (teacher_logits.argmax(-1) == student_logits.argmax(-1)).float()
    p = torch.softmax(teacher_logits.float() / temperature, dim=-1)
    q = torch.softmax(student_logits.float() / temperature, dim=-1)
    return torch.minimum(p, q).sum(-1)


def expected_tokens_iid(alpha: float, gamma: int) -> float:
    """Expected tokens produced per target forward pass with a chain of gamma
    draft tokens, assuming i.i.d. acceptance (Leviathan et al., 2023)."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def expected_tokens_empirical(alphas: np.ndarray, gamma: int) -> float:
    """Same quantity, but using the actual per-position alphas along a sequence:
    a window starting at s yields 1 + sum_{i=1..gamma} prod_{j<i} alpha[s+j]."""
    alphas = np.asarray(alphas, dtype=np.float64)
    n = len(alphas)
    if n == 0:
        return float("nan")
    out = []
    for s in range(n):
        total, prod = 1.0, 1.0
        for j in range(min(gamma, n - s)):
            prod *= alphas[s + j]
            total += prod
        out.append(total)
    return float(np.mean(out))
