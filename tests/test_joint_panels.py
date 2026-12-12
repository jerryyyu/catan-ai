import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_panels import summarize, controls  # noqa: E402


def test_paired_gates_direction_and_late_filter():
    opening = dict(chosen=0, p1=dict(rank=5), policy=dict(rank=2), won=1, p1_win=.3, value_win=.5)
    turn = dict(points=7, winner=1, t12s=.4, joint=.6)
    setup = {'1': [opening]}
    end = {'1': [turn, dict(turn, points=6), dict(turn, points=9)]}
    games = {'1': dict(setup=[dict(rank=4, probability=.8)], end=[dict(probability=.2)]*3)}
    m = summarize(games, setup, end)
    assert m['passed']
    assert m['top4']['gain_ci95'] == [1., 1.]
    assert m['top4']['parent_gain_ci95'] == [0., 0.]
    assert m['end']['gain_ci95'] == pytest.approx([.12, .12])
    assert m['late']['n'] == 2
    games['1']['setup'][0]['probability'] = .1
    assert not summarize(games, setup, end)['passed']
    games['1']['end'].pop()
    with pytest.raises(ValueError):
        summarize(games, setup, end)


def test_changed_p1_control_rejected(tmp_path):
    file = tmp_path/'fake.json'
    file.write_text('{}')
    with pytest.raises(ValueError, match='changed control'):
        controls(file, file, {}, [])
