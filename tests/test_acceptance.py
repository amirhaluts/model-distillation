import math

import numpy as np
import torch

from specdistill.acceptance import expected_tokens_empirical, expected_tokens_iid, token_alpha
from specdistill.data import split_of


def test_identical_distributions_accept_always():
    logits = torch.randn(7, 50)
    assert torch.allclose(token_alpha(logits, logits, 1.0), torch.ones(7), atol=1e-6)
    assert torch.equal(token_alpha(logits, logits, 0.0), torch.ones(7))


def test_disjoint_distributions_never_accept():
    t = torch.full((1, 4), -1e4); t[0, 0] = 0
    s = torch.full((1, 4), -1e4); s[0, 1] = 0
    assert token_alpha(t, s, 1.0).item() < 1e-6
    assert token_alpha(t, s, 0.0).item() == 0.0


def test_alpha_is_sum_of_min_probs():
    p = torch.tensor([[0.48, 0.27, 0.12, 0.13]])
    q = torch.tensor([[0.20, 0.05, 0.02, 0.73]])
    alpha = token_alpha(p.log(), q.log(), 1.0).item()
    assert math.isclose(alpha, 0.20 + 0.05 + 0.02 + 0.13, rel_tol=1e-5)


def test_expected_tokens_limits():
    assert expected_tokens_iid(1.0, 5) == 6.0
    assert expected_tokens_iid(0.0, 5) == 1.0
    assert math.isclose(expected_tokens_iid(0.5, 1), 1.5)
    assert math.isclose(expected_tokens_empirical(np.ones(100), 5), np.mean([1 + min(5, 100 - s) for s in range(100)]))
    assert expected_tokens_empirical(np.zeros(10), 5) == 1.0


def test_split_is_deterministic():
    assert split_of("12345678") == split_of("12345678")
    frac = np.mean([split_of(str(i)) == "eval" for i in range(5000)])
    assert 0.07 < frac < 0.13
