from copy import deepcopy
import hashlib

import pytest

torch = pytest.importorskip('torch')

from catan_ai.bots import make_policy  # noqa: E402
from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_readout import UnifiedReadout, best_plan, candidate_batch  # noqa: E402


def test_readout_widths_share_legal_candidate_prefix_and_pin_checkpoint(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    weights = tmp_path / 'weights.pt'
    torch.save(UnifiedReadout().state_dict(), weights)
    monkeypatch.setenv('CATAN_UNIFIED_READOUT_WEIGHTS', str(weights))
    monkeypatch.setenv('CATAN_UNIFIED_READOUT_SHA256', '0' * 64)
    with pytest.raises(ValueError, match='SHA-256'):
        make_policy('planner_unified_readout_4', 42)
    monkeypatch.setenv('CATAN_UNIFIED_READOUT_SHA256', hashlib.sha256(weights.read_bytes()).hexdigest())
    bots = [make_policy(f'planner_unified_readout_{k}', 42) for k in (4, 8)]
    game = Game.new(list('abcd'), 42)
    while game.phase in ('setup_settlement', 'setup_road'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    seat = game.current
    game.phase = 'actions'
    game.rolled = 6
    for resource in Resource:
        game.players[seat].resources[resource] = 3
    view = Observation.from_game(game, seat)
    slates = [[seq for seq, _ in candidate_batch(bot, view, seat, bot.K)[2]] for bot in bots]
    assert slates[0] == slates[1][:len(slates[0])]
    assert len(slates[1]) > len(slates[0]) >= 2
    for bot, slate in zip(bots, slates):
        picked = bot._pick(view, seat)
        assert picked in slate
        deepcopy(game).apply(seat, picked[0] if picked else {'type': 'end_turn'})


def test_readout_prefers_forced_win_even_when_the_model_score_saturates():
    options = [
        ([{'type': 'end_turn'}], [(1.0, 0)]),
        ([{'type': 'build_city', 'vertex': 4}], [(1.0, None)]),
    ]
    assert best_plan(options, [1.0]) == options[1][0]
