"""E (expansion) must never emit an illegal action (T14 crash, seed 5151598).

The settlement sequences are replayed on the card-counted world, whose bank is 19 minus *estimated* opponent hands.
With the real bank out of brick the estimate kept 0.76 brick, so the replay accepted ``grain -> brick`` and E played
it (IllegalAction in T14 shard 10). Needs NumPy and the local T9 + P1 + t12s weights (never committed)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
CHECKPOINTS = ROOT / 'checkpoints'
HAVE_WEIGHTS = all((CHECKPOINTS / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1', 't12s'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS),
                                 reason='needs numpy and the local T9 + P1 + t12s weights')
SERVED = 'planner_pv2_tiles_va_p1_oh_et_t12s'


def _play(policy, seed, stop=None):
    """Self-play ``seed``; return (game, bots, decisions) at decision ``stop`` or at the end."""
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    game = Game.new([f'{policy}-{i}' for i in range(4)], seed)
    n = 0
    while game.winner is None and game.turn < 1000 and n != stop:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        action = bots[seat].choose(view, seat)
        game.apply(seat, action)  # the engine raises IllegalAction on any illegal choice
        n += 1
    return game, bots, n


@needs_model
def test_t14_crash_state_gets_a_legal_action():
    from catan_ai.engine import Resource
    from catan_ai.observation import Observation
    game, bots, _ = _play(SERVED, 5151598, stop=362)
    seat = game.current
    view = Observation.for_policy(game, seat, bots[seat])
    assert game.bank[Resource.BRICK] == 0 and bots[seat]._world(view).bank[Resource.BRICK] > 0  # the trigger
    action = bots[seat].choose(view, seat)
    assert action in view.legal_actions(seat)
    assert action != {'type': 'bank_trade', 'give': 'grain', 'receive': 'brick'}


@needs_model
@pytest.mark.parametrize('seed', range(990000, 990000 + int(os.environ.get('CATAN_LEGALITY_GAMES', '4'))))
def test_served_bot_self_play_is_always_legal(seed):
    game, _, _ = _play(SERVED, seed)
    assert game.winner is not None or game.turn >= 1000
