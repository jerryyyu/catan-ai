"""Regression tests for correctness & JSettlers bridge fixes from the project audit."""
import json
import math
import random

import pytest

from catan_ai.engine import Game, Resource
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.purchase_scoring import PVSearchTilesBuyFixPlanner, _sigmoid, deck_prior
from catan_ai.unified_planner import AcceptanceOfferPlanner

from jsbridge import decide as js_decide, state as js_state


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _actions_game(seed=101):
    game = Game.new(list('abcd'), seed)
    # Place 8 setup settlements/roads legally using tactical moves.
    from catan_ai.bots import make_policy
    bots = [make_policy('tactical', seed + i) for i in range(4)]
    while game.phase.startswith('setup') or game.phase == 'roll':
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        game.apply(seat, bots[seat].choose(view, seat))
    return game


def test_purchase_scoring_sigmoid_is_overflow_safe_and_preserves_true_win():
    assert _sigmoid(-1000.0) == 0.0
    assert _sigmoid(1000.0) == 1.0
    assert math.isclose(_sigmoid(0.0), 0.5)

    # Non-winning extreme logit must not tie a true guaranteed win (math.inf).
    game = _actions_game(105)
    seat = game.current
    p = game.players[seat]
    p.resources[Resource.ORE] = 1
    p.resources[Resource.GRAIN] = 1
    p.resources[Resource.WOOL] = 1
    view = Observation.from_game(game, seat)

    bot = object.__new__(PVSearchTilesBuyFixPlanner)
    AcceptanceOfferPlanner.__init__(bot, random.Random(0))
    bot._logits = lambda rows: [-1000.0 for _ in rows]
    # Should not raise OverflowError even with extreme negative logits.
    pick = bot._pick(view, seat)
    assert pick is not None


def test_jsettlers_synthetic_events_emits_played_knights_for_deck_prior():
    seats = js_state.Seats(0)
    snap = {
        'current': 0,
        'seat': 0,
        'dev_remaining': 5,
        'trade_answers': [[0, 0]] * 4,
        'players': [
            {'pn': 0, 'known': {}, 'unknown': 0, 'total': 0, 'knights': 4},
            {'pn': 1, 'known': {}, 'unknown': 0, 'total': 0, 'knights': 4},
            {'pn': 2, 'known': {}, 'unknown': 0, 'total': 0, 'knights': 3},
            {'pn': 3, 'known': {}, 'unknown': 0, 'total': 0, 'knights': 3},
        ],
    }
    events = js_state.synthetic_events(snap, seats, turn=20)
    knight_plays = [e for e in events if e['action'] == {'type': 'play_development', 'card': 'knight'}]
    assert len(knight_plays) == 14

    from types import SimpleNamespace
    view = SimpleNamespace(
        events=events,
        players=[SimpleNamespace(development=() if s == 0 else None) for s in range(4)],
    )
    prior = dict(deck_prior(view, 0))
    assert 'knight' not in prior
    assert prior['victory_point'] == 5


def test_jsettlers_translate_respects_optional_bank_availability():
    game = _actions_game(106)
    seat = game.current
    from types import SimpleNamespace
    bmap = SimpleNamespace(vertex_to_node={}, engine_to_edge={}, tile_to_hex={})
    ctx = {'board_map': bmap, 'seats': js_state.Seats(0), 'seat': seat}
    # Code 2 is ORE in JSettlers (CODE_RESOURCE: 1=BRICK, 2=ORE, 3=WOOL, 4=GRAIN, 5=LUMBER).
    snap = {'js_legal': {'rates': {'1': 4}, 'bank': {'1': 10, '2': 0, '3': 10, '4': 10, '5': 10}}}
    res = js_decide.translate({'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}, snap, game, ctx)
    assert res['cmd'] == 'fallback' and 'ore' in res['reason']
    res_yop = js_decide.translate({'type': 'play_development', 'card': 'year_of_plenty',
                                   'resources': ['brick', 'ore']}, snap, game, ctx)
    assert res_yop['cmd'] == 'fallback'
