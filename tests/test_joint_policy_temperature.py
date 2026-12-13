from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_policy_temperature as t  # noqa: E402


@pytest.mark.parametrize("temp,weight", [*t.EXTRA.values(), (4, 0.5)])
def test_gradient(temp, weight):
    scores = torch.tensor([[0.3, 0.5, -torch.finfo(torch.float32).max], [1.0, 0.0, -1.0]], requires_grad=True)
    y = torch.tensor([1, 0])
    logits = torch.tensor([1.0, 3.0, 2.0, 1.0, 0.0])
    mask = scores > -1e5
    loss = t.d.objective(scores, y, mask, logits, temperature=temp, weight=weight)
    target = torch.full_like(scores, -torch.inf).masked_scatter(mask, logits)
    hard = scores.softmax(1) - torch.nn.functional.one_hot(y, 3)
    soft = temp * ((scores / temp).softmax(1) - (target / temp).softmax(1))
    torch.testing.assert_close(torch.autograd.grad(loss, scores)[0], ((1 - weight) * hard + weight * soft) / 2)
    if (temp, weight) == (4, 0.5):
        assert torch.equal(loss, t.d.objective(scores, y, mask, logits))


def test_match_per_game_even_when_totals_same():
    base = dict.fromkeys(["train", "dev", "targets", "parent", "menu", "torch", "config", "columns", "backend"], "ok")
    base["scores"] = {k: [[2, 0, 2, 1], [2, 1, 2, 1]] for k in ["parent", "hard", "mixed"]}
    t.reproduce(base, base)
    for arm in base["scores"]:
        changed = deepcopy(base)
        changed["scores"][arm].reverse()
        with pytest.raises(ValueError, match="drift"):
            t.reproduce(base, changed)
    with pytest.raises(ValueError, match="dev"):
        t.reproduce(base, dict(base, dev=[]))


def test_paired_gate():
    a = np.tile([100.0, 60.0, 85.0, 120.0], (20, 1))
    scores = dict(parent=a, hard=a, mixed=a, T1_w10=a + [0, 1, 0, 0], T1_w50=a + [0, 1, 0, 1], T4_w10=a.copy())
    scores["T4_w10"][0, 1] += 20
    r = t.analyze(scores)
    assert r["T1_w10"]["simultaneous_ci"] == [0.01, 0.01]
    assert r["T1_w10"]["advance"]
    assert not r["T1_w50"]["advance"] and not r["T4_w10"]["advance"]
    assert not t.analyze(dict(scores, parent=a + [0, 2, 0, 0]))["T1_w10"]["advance"]
    with pytest.raises(ValueError, match="unmatched"):
        t.analyze(dict(scores, T4_w10=a + [1, 0, 0, 0]))
