import numpy as np
import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_cache import pack, unpack  # noqa: E402


def test_cache_roundtrip():
    game = Game.new(list('abcd'), 17)
    rows = []
    for i in range(16):
        obs = Observation.from_game(game, game.current)
        rows.append((joint_inputs(obs), dict(value=i % 4, policy=0, belief=[[1, 0, 0, 2, 0]] * 3)))
        game.apply(game.current, obs.actions[0])
    rows.append((joint_inputs(obs, candidates=[]), dict(placement_value=2)))
    data = unpack(pack(rows))
    for i, (x, y) in enumerate(rows):
        assert np.array_equal(data['graph'][i], np.asarray(x['graph'], np.float32))
        assert np.array_equal(data['history'][i], x['history'])
        lo, hi = data['offsets'][i:i+2]
        assert data['actions'][lo:hi].tolist() == [list(a) for a in x['actions']]
        assert data['belief'][i].tolist() == y.get('belief', [[0]*5]*3)
        assert data['labels'][i].tolist() == [y.get(k, -100) for k in ('policy','value','placement_value')]
    with pytest.raises(ValueError, match='policy label'):
        pack([(rows[-1][0], dict(policy=0))])
