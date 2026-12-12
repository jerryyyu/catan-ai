from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_value_panel as v  # noqa: E402


def test_weight_by_turn_resample_by_game():
    a = dict(joint=1., t12s=0., winner=0, points=7)
    b = dict(joint=1., t12s=0., winner=1, points=2)
    games = {5: [a]*3, 6: [b]}
    result = v.summarize(games, lambda r: True)
    assert result['gain'] == .5 and result['lower'] == -1.
    assert result['joint']['bins'][9] == [4, 1., .75]
    assert result['joint']['ece'] == .25
    assert v.summarize(games, lambda r: r['points'] >= 7)['lower'] == 1.
    assert v.summarize(games, lambda r: False) is None


def test_reject_misalignment(monkeypatch):
    monkeypatch.setattr(v, 'turn_rows', lambda data: np.array([0]))
    data = dict(labels=np.array([[-100, 2]]), graph=np.zeros((1, v.GLOBAL+1, 12)))
    row = dict(index=0, winner=2, points=3, seat=2, turn=22, t12s=.2)
    assert v.checked_rows(data, [row])[0]['masked']
    for changed in (dict(index=1), dict(winner=1)):
        with pytest.raises(ValueError):
            v.checked_rows(data, [dict(row, **changed)])
    data['graph'][0, -1, 11] = 1
    with pytest.raises(ValueError):
        v.checked_rows(data, [row])
