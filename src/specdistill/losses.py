"""Distillation losses on top-k teacher logits.

We store, per response position, the teacher's top-k token ids and log-probs.
Every divergence is computed on the same (k+1)-bucket distributions:

    P = [p_t(top-1), ..., p_t(top-k), 1 - sum]     teacher
    Q = [q(top-1),   ..., q(top-k),   1 - sum]     student, at the teacher's top-k ids

Bucketing keeps all three divergences well defined without the teacher's full
distribution, and it is a contraction: TV(P_bucket, Q_bucket) <= TV(p, q), so
minimising the bucketed TV pushes up a lower bound on acceptance.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1e-6
OBJECTIVES = ("ce", "fkl", "rkl", "tv")


def bucket_dists(student_logits: torch.Tensor, t_idx: torch.Tensor, t_logp: torch.Tensor):
    """student_logits [N, V]; t_idx [N, k] (long); t_logp [N, k] -> (P, Q) each [N, k+1]."""
    logq = F.log_softmax(student_logits.float(), dim=-1)
    q_k = logq.gather(-1, t_idx).exp()
    p_k = t_logp.float().exp()
    p_tail = (1 - p_k.sum(-1, keepdim=True)).clamp_min(EPS)
    q_tail = (1 - q_k.sum(-1, keepdim=True)).clamp_min(EPS)
    return torch.cat([p_k, p_tail], -1), torch.cat([q_k, q_tail], -1)


def distill_loss(objective: str, student_logits: torch.Tensor, targets: torch.Tensor,
                 t_idx: torch.Tensor | None = None, t_logp: torch.Tensor | None = None) -> torch.Tensor:
    """Mean loss over N response positions.

    ce  : cross-entropy on the teacher's sampled tokens (sequence-level KD)
    fkl : KL(P || Q)   mass-covering
    rkl : KL(Q || P)   mode-seeking; punishes draft mass where the teacher has little
    tv  : 0.5 * sum |P - Q|  = 1 - bucketed acceptance
    """
    if objective == "ce":
        return F.cross_entropy(student_logits.float(), targets)
    P, Q = bucket_dists(student_logits, t_idx, t_logp)
    if objective == "fkl":
        return (P * (P.clamp_min(EPS).log() - Q.clamp_min(EPS).log())).sum(-1).mean()
    if objective == "rkl":
        return (Q * (Q.clamp_min(EPS).log() - P.clamp_min(EPS).log())).sum(-1).mean()
    if objective == "tv":
        return 0.5 * (P - Q).abs().sum(-1).mean()
    raise ValueError(f"unknown objective {objective!r}; choose from {OBJECTIVES}")
