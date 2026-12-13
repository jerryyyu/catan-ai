"""openhex_daemon.warm: the daemon's start-up load + one throwaway decision must not change any later decision."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.bots import make_policy  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from tools.openhex.decide import Bridge  # noqa: E402

sys.path.insert(0, str(ROOT / 'scripts'))
from openhex_daemon import WARM_GAME_ID, warm  # noqa: E402


def _game_hash(bridge, seed=2690004):
    game = Game.new([f'p{i}' for i in range(4)], seed)
    bots = [bridge.policy_for(f'g{seed}-{i}') for i in range(4)]
    digest = hashlib.sha256()
    while game.winner is None and game.turn < 400:
        seat = game.current
        action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
        digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
    for i in range(4):
        bridge.end_game(f'g{seed}-{i}')
    return digest.hexdigest()


def test_warm_runs_one_decision_and_changes_nothing():
    cold = Bridge('tactical', seed=3, factory=lambda s: make_policy('tactical', s))
    before = _game_hash(cold)
    warmed = Bridge('tactical', seed=3, factory=lambda s: make_policy('tactical', s))
    info = warm(warmed)
    assert info['policy'] == 'tactical' and info['action_type'] == 'build_settlement'
    assert info['load_ms'] >= 0 and info['decide_ms'] >= 0
    assert WARM_GAME_ID not in warmed.policies
    assert _game_hash(warmed) == before
