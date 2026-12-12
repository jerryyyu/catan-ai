import itertools
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_partner_risk as r  # noqa: E402


@pytest.mark.parametrize(
    "give,ask",
    [([1, 0, 0, 0, 0], [0, 0, 0, 0, 1]), ([0, 0, 0, 0, 2], [1, 1, 0, 0, 0]), ([0, 0, 0, 1, 0], [0, 2, 0, 0, 0])],
)
def test_weighted_draws_against_exhaustive_hands(give, ask):
    give, ask = np.array(give), np.array(ask)
    p = np.array([[0.2] * 5, [0.1, 0.25, 0.35, 0.1, 0.2]])
    draws = np.array(list(itertools.product(range(5), repeat=5)))
    hands = np.eye(5, dtype=int)[draws].sum(1)
    weights = p[:, draws].prod(-1)
    payable = (hands >= ask).all(1)
    out = r.risk(p, 5, give, ask)
    for name, cost in r.TARGETS.items():
        new = payable & (hands < cost).any(1) & (hands - ask + give >= cost).all(1)
        assert out[name] == pytest.approx(weights[:, new].sum(1) / weights[:, payable].sum(1))


def test_cannot_pay_and_no_op():
    p = np.full((1, 5), 0.2)
    ask = np.array([0, 0, 0, 0, 2])
    with pytest.raises(ValueError):
        r.risk(p, 1, ask, ask)
    assert all(x[0] == 0 for x in r.risk(p, 6, ask, ask).values())


def test_both_controls_required():
    row = dict(city=[1, 0, 0.3, 0.1, 0.2, 0.5, 0.4], settlement=[1, 0, 0.3, 0.25, 0.2, 0.5, 0.4])
    result = r.summarize(dict.fromkeys(range(5), row))
    assert result["settlement"]["passed"] and not result["city"]["passed"]
