import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_search_twin import losses, targets  # noqa: E402


def test_collapse_then_normalize_even_when_menu_order_differs():
    t = targets(5, 3, [3, 1, 3, 3], [1010., 1009., 1010., 1000.], 0, temperature=.5)
    assert t.support == (1, 3)
    assert t.hard == (0., 1.)
    assert sum(t.soft) == pytest.approx(1.)
    assert t.soft[1] / t.soft[0] == pytest.approx(math.exp(2))


def test_tie_keeps_first_plan_and_common_mask():
    torch = pytest.importorskip('torch')
    t = targets(3, 2, [2, 0], [5., 5.], 0, temperature=1)
    x = torch.tensor([1., 999., 3.], requires_grad=True)
    with pytest.raises(ValueError):
        losses(torch.cat((x, x)), t)
    hard, soft = losses(x, t)
    assert hard.item() == pytest.approx(math.log1p(math.exp(-2)))
    assert soft.item() == pytest.approx(hard.item() + 1)
    soft.backward()
    assert x.grad[1].item() == 0


def test_keep_non_search_and_overrides_identical():
    assert targets(2, 0, [], [], None, temperature=1) is None
    assert targets(2, 0, [0, 0], [1., 2.], 1, temperature=1) is None
    assert targets(2, 0, [0, 1], [1., 2.], 1, temperature=1, overridden=True) is None


@pytest.mark.parametrize('change', [
    dict(chosen=1), dict(chosen=False), dict(submitted=1), dict(first_moves=[0, -1]),
    dict(scores=[1.]), dict(scores=[math.nan, 0]), dict(temperature=0), dict(temperature=math.inf),
])
def test_reject_misaligned_or_invalid_targets(change):
    args = dict(menu_size=2, submitted=0, first_moves=[0, 1], scores=[1., 1.], chosen=0, temperature=1)
    with pytest.raises(ValueError):
        targets(**(args | change))
