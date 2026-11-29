import math

import torch

from specdistill.acceptance import token_alpha
from specdistill.losses import bucket_dists, distill_loss


def _topk(logits, k):
    logp = torch.log_softmax(logits, -1)
    v, i = logp.topk(k, -1)
    return i, v


def test_buckets_are_distributions():
    t, s = torch.randn(5, 30), torch.randn(5, 30)
    i, v = _topk(t, 4)
    P, Q = bucket_dists(s, i, v)
    assert P.shape == (5, 5) and torch.allclose(P.sum(-1), torch.ones(5), atol=1e-4)
    assert torch.allclose(Q.sum(-1), torch.ones(5), atol=1e-4)


def test_divergences_zero_when_student_equals_teacher():
    t = torch.randn(6, 40)
    i, v = _topk(t, 8)
    for obj in ("fkl", "rkl", "tv"):
        assert distill_loss(obj, t, None, i, v).item() < 1e-4


def test_bucketed_tv_lower_bounds_true_tv():
    torch.manual_seed(0)
    t, s = torch.randn(20, 50) * 2, torch.randn(20, 50) * 2
    true_tv = 1 - token_alpha(t, s, 1.0)
    for k in (1, 4, 16, 50):
        i, v = _topk(t, k)
        P, Q = bucket_dists(s, i, v)
        bucket_tv = 0.5 * (P - Q).abs().sum(-1)
        assert torch.all(bucket_tv <= true_tv + 1e-5)
    # with k = vocab the bucket tail is empty and the bound is tight
    i, v = _topk(t, 50)
    P, Q = bucket_dists(s, i, v)
    assert torch.allclose(0.5 * (P - Q).abs().sum(-1), true_tv, atol=1e-4)


def test_losses_have_gradients():
    t = torch.randn(4, 20)
    s = torch.randn(4, 20, requires_grad=True)
    i, v = _topk(t, 5)
    for obj in ("ce", "fkl", "rkl", "tv"):
        s.grad = None
        loss = distill_loss(obj, s, t.argmax(-1), i, v)
        loss.backward()
        assert s.grad is not None and torch.isfinite(s.grad).all() and s.grad.abs().sum() > 0
        assert math.isfinite(loss.item())
