from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_picker_speed import PLAN, Pair, irrelevant, summary  # noqa: E402


def test_buy_must_survive_cut_and_no_children_can_compete():
    buy = dict(type='buy_development')
    stop = dict(type='end_turn')
    knight = dict(type='play_development', card='knight')
    assert irrelevant([stop, knight], 1)
    assert irrelevant([stop, buy], 2)
    assert not irrelevant([stop, buy, knight], 2)
    assert not irrelevant([stop, buy, dict(type='build_road')], 4)
    assert not irrelevant([dict(type='play_development', card='road_building')], 4)


def test_gate_and_mismatch():
    row = dict(index=3, arms=[dict(digest='a', cpu=150, wall=200),dict(digest='a', cpu=100, wall=140)])
    games = {i: [row] for i in range(PLAN['games'])}
    assert summary(games)['passed']
    row['arms'][0]['cpu'] = 110
    assert not summary(games)['passed']
    row['arms'][0]['digest'] = 'b'
    with pytest.raises(ValueError):
        summary(games)


def test_exact_paths_on_loaded_hand():
    from catan_ai.engine import Game, RESOURCES
    from catan_ai.observation import Observation
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout

    if not Path('checkpoints/value_tiles_va_t12s.npz').exists():
        pytest.skip('requires local release exports')
    game = Game.new(list('abcd'), 172)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase, game.rolled = 'actions', 6
    torch.manual_seed(172)
    bot = Pair(JointModel(board_layout()).eval(), dict(width=4, depth=5, prior_weight=.05, max_penalty=.15))
    for copies in (4, 1, 0):
        game.players[game.current].resources = {r: copies for r in RESOURCES}
        obs = Observation.from_game(game, game.current)
        bot.read_history = lambda obs=obs: tuple(obs.events)
        a,b = bot.compare(obs, obs.actions[0])['arms']
        assert a['digest'] == b['digest']
