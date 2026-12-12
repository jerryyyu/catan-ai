import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_rescore import matched, panel  # noqa: E402


def test_update_diagnostic_parent_only():
    opening = {'1': [dict(p1=dict(rank=6), p1_win=.2, won=1, policy=dict(rank=5), value_win=.1)]}
    turns = {'1': [dict(points=8, t12s=.4, winner=1, joint=.5)]}
    six = {'1': dict(setup=[dict(rank=4, probability=.8)], end=[dict(probability=.2)])}
    a, b = matched(opening, turns, six)
    m = panel.summarize(six, a, b)
    assert m['passed']
    for key in ('top4', 'placement', 'end', 'late'):
        assert m[key]['parent_gain_ci95'] == [0., 0.]
    assert opening['1'][0]['value_win'] == .1 and turns['1'][0]['joint'] == .5
    with pytest.raises(ValueError):
        matched(opening, turns, {})
    six['1']['end'].clear()
    with pytest.raises(ValueError):
        matched(opening, turns, six)
