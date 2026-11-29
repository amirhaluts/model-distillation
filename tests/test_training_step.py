"""The training path (batching, response-position gather, losses) must move the
student toward a peaked teacher distribution."""

import math

import torch

from specdistill.experiment import _batch
from specdistill.losses import distill_loss
from specdistill.models import load_model


class _FakeTok:
    def __len__(self):
        return 300


def _examples(k=4):
    # teacher puts 0.85 on token 7, 0.1 on token 9, rest spread; responses of length 5
    logp = torch.log(torch.tensor([0.85, 0.10, 0.03, 0.01]))[:k].repeat(5, 1).half()
    idx = torch.tensor([7, 9, 11, 13])[:k].repeat(5, 1)
    return [{"prompt": [1, 2, 3, 4], "resp": [7, 7, 9, 7, 7], "idx": idx, "logp": logp},
            {"prompt": [5, 6], "resp": [7, 9, 7, 7, 7], "idx": idx, "logp": logp}]


def _run(objective, steps=60):
    torch.manual_seed(0)
    model = load_model("tiny-random:3", _FakeTok(), "float32", "cpu")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    ids, mask, rows, cols, tgt, t_idx, t_logp = _batch(_examples(), 4, 0, "cpu")
    assert rows.tolist() == [0] * 5 + [1] * 5
    assert cols.tolist() == [3, 4, 5, 6, 7, 1, 2, 3, 4, 5]  # positions predicting the response tokens
    assert tgt.tolist() == [7, 7, 9, 7, 7, 7, 9, 7, 7, 7]
    losses, p7 = [], []
    for _ in range(steps):
        h = model.model(input_ids=ids, attention_mask=mask).last_hidden_state[rows, cols]
        logits = model.lm_head(h)
        loss = distill_loss(objective, logits, tgt, t_idx, t_logp)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        p7.append(torch.softmax(logits.detach(), -1)[:, 7].mean().item())
    return losses, p7


def test_each_objective_learns_the_teacher():
    for obj in ("ce", "fkl", "rkl", "tv"):
        losses, p7 = _run(obj)
        assert all(math.isfinite(x) for x in losses), obj
        assert losses[-1] < 0.5 * losses[0], (obj, losses[0], losses[-1])
        assert p7[-1] > 0.6, (obj, p7[-1])  # student moves most mass onto the teacher's top token
