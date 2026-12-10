"""Regression tests for correctness & JSettlers bridge fixes from the project audit."""
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import sys

import pytest

from catan_ai.belief import BeliefFailure
from catan_ai.engine import Game, Resource
from catan_ai.exact_search import turn_sequences
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.purchase_scoring import PVSearchTilesBuyFixPlanner, _sigmoid, deck_prior
from catan_ai.pv_search import PVSearchS1Planner
from catan_ai.puct_search import CatanEnv, PUCTSearchPlanner
from catan_ai.unified_planner import AcceptanceOfferPlanner

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools' / 'jsettlers'))
from jsbridge import decide as js_decide, state as js_state  # noqa: E402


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


def test_exact_search_turn_sequences_expands_buy_development():
    game = _actions_game(101)
    seat = game.current
    p = game.players[seat]
    for r in Resource:
        p.resources[r] = 0
    p.resources[Resource.ORE] = 1
    p.resources[Resource.GRAIN] = 1
    p.resources[Resource.WOOL] = 1
    view = Observation.from_game(game, seat)
    planner = AcceptanceOfferPlanner(random.Random(0))
    seqs, _, _ = turn_sequences(planner, view, seat, max_nodes=200, max_states=50)
    assert any(seq == [{'type': 'buy_development'}] for seq in seqs), seqs


def test_exact_search_does_not_expand_buy_development_when_deck_empty():
    game = _actions_game(102)
    seat = game.current
    p = game.players[seat]
    for r in Resource:
        p.resources[r] = 0
    p.resources[Resource.ORE] = 1
    p.resources[Resource.GRAIN] = 1
    p.resources[Resource.WOOL] = 1
    # Simulate 25 prior purchases in public events.
    for _ in range(25):
        game.events.append({
            'public': {'seat': seat, 'turn': 1, 'phase': 'actions',
                       'action': {'type': 'buy_development'},
                       'counts': [0, 0, 0, 0], 'public_points': [2, 2, 2, 2],
                       'winner': None, 'turn_owner': seat},
            'private': {},
        })
    game.deck.clear()
    view = Observation.from_game(game, seat)
    planner = AcceptanceOfferPlanner(random.Random(0))
    seqs, _, _ = turn_sequences(planner, view, seat, max_nodes=200, max_states=50)
    assert not any(any(a['type'] == 'buy_development' for a in seq) for seq in seqs)


def test_puct_and_s1_clear_buffered_plan_during_free_roads():
    game = _actions_game(103)
    seat = game.current
    game.phase = 'free_roads'
    game.free_roads = 2
    game.players[seat].resources[Resource.BRICK] = 1
    game.players[seat].resources[Resource.LUMBER] = 1
    view = Observation.from_game(game, seat)
    legal_road = view.legal_actions(seat)[0]

    s1 = object.__new__(PVSearchS1Planner)
    AcceptanceOfferPlanner.__init__(s1, random.Random(0))
    s1._plan = ((view.turn, seat), [legal_road])
    s1.choose(view, seat)
    assert s1._plan is None

    puct = object.__new__(PUCTSearchPlanner)
    AcceptanceOfferPlanner.__init__(puct, random.Random(0))
    puct._plan = ((view.turn, seat), [legal_road])
    puct._tiles_turn = None
    puct._ended = None
    puct._searches = None
    puct.diagnostics = []
    puct.choose(view, seat)
    assert puct._plan is None


def test_puct_sample_never_deals_winning_vp_to_9_point_opponent():
    game = _actions_game(104)
    seat = game.current
    opp = (seat + 1) % 4
    # Put opponent at 9 public points (4 cities + 1 settlement = 9).
    p = game.players[opp]
    verts = sorted(set(range(len(game.board.vertices))) - game.occupied().keys())
    p.settlements = {verts[0]}
    p.cities = set(verts[1:5])
    assert p.public_points == 9

    planner = AcceptanceOfferPlanner(random.Random(0))
    own_pub = [p.public_points for p in game.players]
    inputs = {
        'seat': seat,
        'base': deepcopy(game, {id(game.board): game.board}),
        'estimates': [{r: 0.0 for r in Resource} for _ in range(4)],
        'unseen': ['victory_point'] * 5 + ['knight'] * 10,
        'counts': [0, 0, 0, 0],
        'dev_counts': [0 if s != opp else 2 for s in range(4)],
        'own_turn_public_points': own_pub,
        'root_candidates': [],
        'key': 'test-vp-cap',
    }

    class _DummyPlanner:
        def served_bots(self):
            return [planner for _ in range(4)]

    env = CatanEnv(_DummyPlanner(), inputs)
    for i in range(100):
        sampled = env.sample(i)['world']
        assert sampled.players[opp].points < 10


def test_puct_sample_jointly_allocates_scarce_non_vp_across_multiple_opponents():
    game = _actions_game(104)
    seat = game.current
    opp1 = (seat + 1) % 4
    opp2 = (seat + 2) % 4
    # Put opp2 at 9 public points while opp1 has <9 public points.
    verts = sorted(set(range(len(game.board.vertices))) - game.occupied().keys())
    game.players[opp2].settlements = {verts[0]}
    game.players[opp2].cities = set(verts[1:5])
    assert game.players[opp2].public_points == 9
    assert game.players[opp1].public_points < 9

    planner = AcceptanceOfferPlanner(random.Random(0))
    dev_counts = [0, 0, 0, 0]
    dev_counts[opp1] = 1
    dev_counts[opp2] = 1
    inputs = {
        'seat': seat,
        'base': deepcopy(game, {id(game.board): game.board}),
        'estimates': [{r: 0.0 for r in Resource} for _ in range(4)],
        'unseen': ['victory_point'] * 5 + ['knight'],
        'counts': [0, 0, 0, 0],
        'dev_counts': dev_counts,
        'own_turn_public_points': [p.public_points for p in game.players],
        'root_candidates': [],
        'key': 'test-scarce-non-vp',
    }

    class _DummyPlanner:
        def served_bots(self):
            return [planner for _ in range(4)]

    env = CatanEnv(_DummyPlanner(), inputs)
    for i in range(50):
        sampled = env.sample(i)['world']
        assert sampled.players[opp2].points == 9
        assert [c for c, _ in sampled.players[opp2].development] == ['knight']
        assert [c for c, _ in sampled.players[opp1].development] == ['victory_point']
        assert sorted(sampled.deck) == ['victory_point'] * 4

    # When both 9-point opponents need a non-VP card and only one knight exists, reject explicitly.
    verts2 = sorted(set(range(len(game.board.vertices))) - game.occupied().keys())
    game.players[opp1].settlements = {verts2[0]}
    game.players[opp1].cities = set(verts2[1:5])
    assert game.players[opp1].public_points == 9
    bad_inputs = dict(inputs, base=deepcopy(game, {id(game.board): game.board}),
                      own_turn_public_points=[p.public_points for p in game.players])
    bad_env = CatanEnv(_DummyPlanner(), bad_inputs)
    with pytest.raises(BeliefFailure, match='infeasible'):
        bad_env.sample(0)


def test_puct_off_turn_longest_road_allows_10_vp_and_choose_falls_back_on_infeasible():
    from catan_ai.puct_search import env_inputs

    game = _actions_game(104)
    seat = game.current
    opp = (seat + 1) % 4
    # Simulate opp ending their last own turn at 7 public points, then gaining Longest Road off-turn to 9.
    verts = sorted(set(range(len(game.board.vertices))) - game.occupied().keys())
    game.players[opp].settlements = {verts[0]}
    game.players[opp].cities = set(verts[1:4])  # 7 public points
    game.players[opp].longest_road_award = True  # +2 off-turn -> 9 public points now
    game.longest_road_holder = opp
    game.players[opp].development = [('victory_point', 1)]
    game.events.append({
        'public': {'seat': opp, 'turn': game.turn, 'phase': 'actions',
                   'action': {'type': 'end_turn'},
                   'counts': [0, 0, 0, 0], 'public_points': [2 if s != opp else 7 for s in range(4)],
                   'winner': None, 'turn_owner': opp},
        'private': {},
    })
    # Account for all 20 non-VP cards as already played so only VPs remain unseen.
    for card, n in (('knight', 14), ('road_building', 2), ('year_of_plenty', 2), ('monopoly', 2)):
        for _ in range(n):
            game.events.append({
                'public': {'seat': seat, 'turn': game.turn, 'phase': 'actions',
                           'action': {'type': 'play_development', 'card': card},
                           'counts': [0, 0, 0, 0], 'public_points': [p.public_points for p in game.players],
                           'winner': None, 'turn_owner': seat},
                'private': {},
            })

    view = Observation.from_game(game, seat)
    inputs = env_inputs(view, seat, 'off-turn-lr', [])
    assert inputs['own_turn_public_points'][opp] == 7
    assert inputs['unseen'] == ['victory_point'] * 5

    planner = AcceptanceOfferPlanner(random.Random(0))
    class _DummyPlanner:
        def served_bots(self):
            return [planner for _ in range(4)]

    env = CatanEnv(_DummyPlanner(), inputs)
    sampled = env.sample(0)['world']
    assert sampled.players[opp].points == 10
    assert [c for c, _ in sampled.players[opp].development] == ['victory_point']

    # Now verify public PUCTSearchPlanner.choose() routes a genuinely infeasible view to legal fallback.
    game.events.append({
        'public': {'seat': opp, 'turn': game.turn, 'phase': 'actions',
                   'action': {'type': 'end_turn'},
                   'counts': [0, 0, 0, 0], 'public_points': [2 if s != opp else 9 for s in range(4)],
                   'winner': None, 'turn_owner': opp},
        'private': {},
    })
    # Give seat a legal build so choose() enters search().
    game.players[seat].resources[Resource.BRICK] = 1
    game.players[seat].resources[Resource.LUMBER] = 1
    bad_view = Observation.from_game(game, seat)

    puct = object.__new__(PUCTSearchPlanner)
    AcceptanceOfferPlanner.__init__(puct, random.Random(0))
    puct._logits = lambda rows: [0.0 for _ in rows]
    puct.search_salt = 'infeasible-fallback'
    puct.diagnostics = []
    puct._bots = None
    puct._plan = None
    puct._ended = None
    puct._searches = None
    puct._tiles_turn = None
    puct._use_pool = False
    puct.workers = 1
    puct.max_simulations = 16

    chosen = puct.choose(bad_view, seat)
    assert chosen in bad_view.actions
    assert puct.diagnostics and puct.diagnostics[-1]['fallback'] is True
    assert puct.diagnostics[-1]['reason'] == 'belief_failure'
    assert 'infeasible' in puct.diagnostics[-1]['belief_failure']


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


def test_constraint_belief_failure_is_belief_failure():
    # BeliefFailure is a subclass of RuntimeError and raised by solve_resources on unsat.
    assert issubclass(BeliefFailure, RuntimeError)
    z3 = pytest.importorskip('z3', reason='run with --group solver')
    _ = z3
    from catan_ai.constraint_belief import solve_resources
    from catan_ai.engine import RESOURCES
    from types import SimpleNamespace
    players = [SimpleNamespace(resources={r: 0 for r in RESOURCES}, resource_count=0,
                               development=() if s == 0 else None, development_turns=() if s == 0 else None,
                               development_count=0) for s in range(4)]
    grant = {'action': {'type': 'setup_settlement'}, 'seat': 1, 'turn': 0, 'turn_owner': 1,
             'phase': 'actions', 'public_points': [0] * 4, 'winner': None,
             'counts': [0, 1, 0, 0], 'resource_deltas': [{}, {'ore': 1}, {}, {}]}
    steal = {'action': {'type': 'steal', 'victim': 1}, 'seat': 2, 'turn': 0, 'turn_owner': 2,
             'phase': 'actions', 'public_points': [0] * 4, 'winner': None,
             'counts': [0, 0, 2, 0]}
    view = SimpleNamespace(events=[grant, steal], seat=0, players=players)
    with pytest.raises(BeliefFailure, match='unsat'):
        solve_resources(view)
