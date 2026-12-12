from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_value_mix import GLOBAL, PLAYER_START, collect, report  # noqa: E402


def test_gates_require_late_gain_even_when_overall_improves():
    row = dict(points=7, opponent=7, private=0, road=True, army=False, won=1, t12s=.75, joint=.5)
    early = dict(row, points=6, t12s=.1, joint=.9)
    m = report({i: [row, early] for i in range(5)})
    assert m['all']['blend'] < m['all']['t12s'] and not m['passed']
    assert m['late']['n'] == m['late_tied_behind']['n'] == 5
    assert report({i: [dict(row, joint=1)] for i in range(5)})['passed']
    with pytest.raises(ValueError):
        report({1: [early]})


def test_only_own_private_points_and_matched_winner():
    x = np.zeros((1, GLOBAL+1, 35))
    x[0, PLAYER_START:GLOBAL, 6] = [.7, .5, .8, .6]
    x[0, PLAYER_START, 17] = .2
    data = dict(graph=x, labels=np.array([[1, 2]]))
    t = dict(points=7, winner=2, index=0, t12s=.35)
    row, = collect(data, [t], [dict(probability=.4)])
    assert row['private'] == 1 and row['opponent'] == 8 and not row['won']
    with pytest.raises(ValueError):
        collect(data, [dict(t, winner=0)], [dict(probability=.4)])
