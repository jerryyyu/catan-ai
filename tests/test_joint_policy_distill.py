from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_policy_distill as d  # noqa: E402


def test_actions_exclude_proposals_and_confirmation():
    a = np.zeros((3, 16), np.int32)
    a[-1, 1] = d.fit.KINDS.index("offer_trade")
    a[-1, 5] = d.fit.HEADS.index("proposal")
    assert d.prefix(a) == 2
    with pytest.raises(ValueError):
        d.prefix(a[::-1])
    a[:, 1] = d.fit.KINDS.index("settle")
    a[:, 5] = d.fit.HEADS.index("confirmation")
    assert d.prefix(a) == 0


def test_temperature_mask_padding_and_gradient():
    scores = torch.tensor([[0.1, 0.2, 0.0], [0.5, 0.4, 0.9]], requires_grad=True)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    labels = torch.tensor([0, 2])
    teacher = torch.tensor([4.0, 2.0, 1.0, 2.0, 3.0])

    def loss(x, m):
        return d.objective(x.masked_fill(~m, torch.finfo(x.dtype).min), labels, m, teacher)

    result = loss(scores, mask)
    individual = []
    for i, t in enumerate(teacher.split([2, 3])):
        a = scores[i, : len(t)]
        q = (t / 4).softmax(0)
        individual.append(
            -0.5 * a.log_softmax(0)[labels[i]] + 8 * (q * (q.log() - (a / 4).log_softmax(0))).sum()
        )
    torch.testing.assert_close(result, torch.stack(individual).mean())
    padded = torch.nn.functional.pad(scores, (0, 7), value=999)
    larger = loss(padded, torch.nn.functional.pad(mask, (0, 7)))
    torch.testing.assert_close(result, larger)
    grad = torch.autograd.grad(result, scores)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(larger, scores)[0])
    assert grad.isfinite().all() and grad[0, -1] == 0


def test_packed_rows_and_training(monkeypatch):
    monkeypatch.setitem(d.CONFIG, "batch", 2)
    data = (
        torch.randn(7, 3),
        torch.tensor([0, 2, 1]),
        torch.tensor([2, 3, 2]),
        np.array([0, 1, 1]),
        torch.tensor([2.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
    )
    first = next(d.batches(data, torch.tensor([2, 1, 0])))
    assert first[-1].tolist() == [4.0, 5.0, 1.0, 2.0, 3.0]
    assert torch.equal(first[1], data[0][[5, 6, 2, 3, 4]])
    parent = torch.nn.Linear(3, 5).requires_grad_(False)
    hard = d.train(parent, data, False)
    mixed = d.train(parent, data, True)
    for head in (hard, mixed):
        assert not torch.equal(parent.weight, head.weight)
        panel = d.evaluate(head, data)
        assert panel[:, 0].tolist() == [1, 2] and np.isfinite(panel).all()


def test_no_parent_or_nll_regression():
    hard = np.tile([100.0, 60.0, 90.0, 120.0], (50, 1))
    mixed = hard + [0, 1, 0, 0]
    assert d.compare(hard, hard, mixed)["advance"]
    assert not d.compare(mixed + [0, 1, 0, 0], hard, mixed)["advance"]
    assert not d.compare(hard, hard, mixed + [0, 0, 0, 0.1])["advance"]
    with pytest.raises(ValueError):
        d.compare(hard, hard, mixed + [1, 0, 0, 0])
