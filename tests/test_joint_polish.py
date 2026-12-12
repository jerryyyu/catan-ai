from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_polish import KINDS, compare, fit, select  # noqa: E402


def test_labeled_turns_and_afterstates():
    y = np.full((20, 3), -100)
    y[1:16:2, 2] = [0, 1, 2, 3]*2
    y[17] = [1, 2, -100]
    actions = np.zeros((40, 6), dtype=int)
    actions[:, 1] = KINDS.index('end_turn')
    data = dict(labels=y, offsets=np.arange(21)*2, actions=actions)
    idx, result = select(data)
    assert list(idx) == [*range(1, 16, 2), 17]
    assert list(result) == [0, 1, 2, 3]*2+[2]
    y[17, 1] = -100
    with pytest.raises(ValueError):
        select(data)


def test_paired_gate():
    base = np.array([[1., .2, 1.], [2., .4, 2.]])
    good = base * [1, .9, 1]
    assert compare(base, good)['passed']
    assert not compare(base, base)['passed']
    assert not compare(base, good * [1, 1, 1.01])['passed']
    with pytest.raises(ValueError):
        compare(base, good[::-1])


def test_head_is_independent_of_parent_and_dev_labels():
    parent = torch.nn.Linear(3, 4).requires_grad_(False)
    initial = parent.weight.clone()
    panel = torch.eye(3), torch.arange(3), np.arange(3)
    a, _, _ = fit(parent, panel, panel)
    b, _, _ = fit(parent, panel, (panel[0], panel[1]+1, panel[2]))
    assert torch.equal(parent.weight, initial)
    assert not torch.equal(a.weight, initial)
    assert torch.equal(a.weight, b.weight)


@pytest.mark.parametrize('size', [1, 512, 513, 1480])
def test_padding_never_enters_the_panel(size):
    from scripts.joint_polish import fixed_batches
    blocks = list(fixed_batches(size))
    assert all(len(idx) == 512 and idx.max() < size for idx, n in blocks)
    assert torch.equal(torch.cat([idx[:n] for idx, n in blocks]), torch.arange(size))
