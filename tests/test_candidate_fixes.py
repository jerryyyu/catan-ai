"""Unit and regression tests for ``planner_pv2_tiles_t9_fix`` (StrategyFixValueArmT9Planner)."""
from copy import deepcopy
import json
from pathlib import Path
import random

import pytest

from catan_ai.bots import make_policy
from catan_ai.candidate_fixes import StrategyFixValueArmT9Planner, _replay_safe, _setup_road_score
from catan_ai.engine import Game, Resource
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.power import check_design
from catan_ai.unified_planner import AcceptanceOfferPlanner

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _make_stub_fix():
    bot = object.__new__(StrategyFixValueArmT9Planner)
    AcceptanceOfferPlanner.__init__(bot, random.Random(0))
    bot._logits = lambda rows: [0.0 for _ in rows]
    return bot


def test_setup_road_prefers_legal_distance2_site_over_illegal_distance1():
    game = Game.new(list('abcd'), 501)
    # Place seat 0's first settlement on an interior vertex that has 3 incident edges.
    v0 = next(v for v, nbrs in enumerate(game.board.neighbors) if len(nbrs) == 3)
    game.apply(0, {'type': 'build_settlement', 'vertex': v0})
    assert game.phase == 'setup_road'
    # Occupy all distance-2 neighbors of one branch so that branch has NO legal distance-2 site.
    n0, n1, n2 = game.board.neighbors[v0]
    for d2 in game.board.neighbors[n0]:
        if d2 != v0:
            game.players[1].settlements.add(d2)
    view = Observation.from_game(game, 0)
    bot = _make_stub_fix()
    chosen = bot.choose(view, 0)
    assert chosen['type'] == 'build_road'
    # Must NOT pick the edge whose distance-2 targets are all blocked.
    assert tuple(sorted(chosen['edge'])) != tuple(sorted((v0, n0)))
    assert _setup_road_score(view, 0, [v0, n0])[0] == 0
    assert _setup_road_score(view, 0, chosen['edge'])[0] == 1


def test_second_setup_settlement_values_starting_resources():
    game = Game.new(list('abcd'), 502)
    bots = [make_policy('tactical', 502 + s) for s in range(4)]
    # Advance to setup_index == 4 (second round of setup settlements).
    while not (game.phase == 'setup_settlement' and game.setup_index == 4):
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        game.apply(s, bots[s].choose(view, s))
    seat = game.current
    view = Observation.from_game(game, seat)
    bot = _make_stub_fix()
    action = bot.choose(view, seat)
    assert action in view.actions
    # Confirm _grant_adjacent changes the evaluated value for producing vertices.
    from catan_ai.tactical import public_projection
    root = public_projection(view)
    v = action['vertex']
    c_no_grant = deepcopy(root, {id(root.board): root.board})
    c_no_grant.players[seat].settlements.add(v)
    c_grant = deepcopy(root, {id(root.board): root.board})
    c_grant.players[seat].settlements.add(v)
    c_grant._grant_adjacent(v, seat)
    assert sum(c_grant.players[seat].resources.values()) > 0
    assert bot._value(c_grant, seat) > bot._value(c_no_grant, seat)


def test_world_populates_deck_so_plan_value_sees_buy_development():
    game = Game.new(list('abcd'), 503)
    bots = [make_policy('tactical', 503 + s) for s in range(4)]
    while game.phase != 'actions':
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        game.apply(s, bots[s].choose(view, s))
    seat = game.current
    for r in Resource:
        game.players[seat].resources[r] = 0
    game.players[seat].resources[Resource.ORE] = 1
    game.players[seat].resources[Resource.GRAIN] = 1
    game.players[seat].resources[Resource.WOOL] = 1
    view = Observation.from_game(game, seat)

    old = AcceptanceOfferPlanner(random.Random(0))
    fixed = _make_stub_fix()
    w_old = old._world(view)
    w_fix = fixed._world(view)
    assert w_old.deck == []
    assert w_fix.deck == ['unknown']
    assert fixed._plan_value(w_fix, seat) > old._plan_value(w_old, seat)


def _actions_game(seed):
    game = Game.new(list('abcd'), seed)
    bots = [make_policy('tactical', seed + s) for s in range(4)]
    while game.phase != 'actions':
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        game.apply(s, bots[s].choose(view, s))
    return game


def test_replay_safe_recovers_legal_bank_trade_under_float_overflow():
    game = Game.new(list('abcd'), 504)
    bots = [make_policy('tactical', 504 + s) for s in range(4)]
    while game.phase != 'actions':
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        game.apply(s, bots[s].choose(view, s))
    seat = game.current
    game.players[seat].resources[Resource.BRICK] = 4
    view = Observation.from_game(game, seat)
    trade = {'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}
    assert trade in view.actions

    bot = _make_stub_fix()
    world = bot._world(view)
    # Artificially overflow estimated opponent Ore above 19 so world.bank[ORE] < 0.
    world.players[(seat + 1) % 4].resources[Resource.ORE] = 20.0
    opp_before = [dict(world.players[s].resources) for s in range(4) if s != seat]
    assert world.bank[Resource.ORE] < 0
    # Old pv_search._replay drops this known-legal bank trade.
    from catan_ai.pv_search import _replay as old_replay
    assert old_replay(world.clone(), seat, [trade]) is None

    replayed = _replay_safe(world, seat, [trade], view.legal_actions(seat))
    assert replayed is not None
    assert replayed[0].players[seat].resources[Resource.ORE] == game.players[seat].resources[Resource.ORE] + 1
    # Opponent hands must be restored identically (no bias toward bank trades in encoding).
    opp_after = [dict(replayed[0].players[s].resources) for s in range(4) if s != seat]
    assert opp_after == opp_before


def test_replay_safe_year_of_plenty_float_boundary_never_drops():
    game = _actions_game(504)
    seat = game.current
    game.players[seat].development = [('year_of_plenty', game.turn - 1)]
    game.players[seat].resources[Resource.ORE] = 1
    view = Observation.from_game(game, seat)
    yop_same = {'type': 'play_development', 'card': 'year_of_plenty', 'resources': ['ore', 'ore']}
    assert yop_same in view.actions
    root_legal = view.legal_actions(seat)

    bot = _make_stub_fix()
    base = bot._world(view)
    rng = random.Random(12345)
    for _ in range(200):
        w = base.clone()
        # Adversarial non-dyadic float splits summing right over 19 - own - 2 = 16.
        for s in range(4):
            if s != seat:
                w.players[s].resources[Resource.ORE] = 5.5 + rng.random() * 3.0 + rng.choice([1 / 3, 1 / 7, 1 / 9, 0.1])
        opp_before = [dict(w.players[s].resources) for s in range(4) if s != seat]
        replayed = _replay_safe(w, seat, [yop_same], root_legal)
        assert replayed is not None
        assert replayed[0].players[seat].resources[Resource.ORE] == 3
        opp_after = [dict(replayed[0].players[s].resources) for s in range(4) if s != seat]
        assert opp_after == opp_before


def test_trade_response_allows_own_winning_trade_when_we_sit_at_8_plus():
    game = _actions_game(505)
    owner = game.current
    responder = (owner + 1) % 4
    verts = sorted(set(range(len(game.board.vertices))) - game.occupied().keys())
    # Both seats at 8+ public points, responder (9 pts) can build a city to win immediately with the trade.
    game.players[owner].cities = set(verts[:4])  # 8 public points, no buildable hand
    for r in Resource:
        game.players[owner].resources[r] = 0
        game.players[responder].resources[r] = 0
    game.players[owner].resources[Resource.ORE] = 1
    game.players[responder].cities = set(verts[4:7])  # 3 cities = 6 pts
    game.players[responder].settlements = set(verts[7:10])  # 3 settlements = 3 pts -> 9 public points
    game.players[responder].resources[Resource.ORE] = 2
    game.players[responder].resources[Resource.GRAIN] = 2
    game.players[responder].resources[Resource.WOOL] = 1
    game.phase = 'trade_response'
    game.current = responder
    game.trade_offer = {'owner': owner, 'recipient': responder, 'give': {'ore': 1}, 'receive': {'wool': 1}}
    view = Observation.from_game(game, responder)
    bot = _make_stub_fix()
    assert bot.choose(view, responder) == {'type': 'accept_trade'}


def test_trade_response_refuses_leader_and_winning_kingmake():
    game = Game.new(list('abcd'), 505)
    bots = [make_policy('tactical', 505 + s) for s in range(4)]
    while game.phase != 'actions':
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        game.apply(s, bots[s].choose(view, s))
    owner = game.current
    responder = (owner + 1) % 4
    # Give owner 8 public points (leader >= LEADER_POINTS) and resources to offer a very sweet trade.
    verts = sorted(set(range(len(game.board.vertices))) - game.occupied().keys())
    game.players[owner].cities = set(verts[:4])  # 8 public points
    game.players[owner].resources[Resource.ORE] = 3
    game.players[owner].resources[Resource.GRAIN] = 1
    game.players[responder].resources[Resource.GRAIN] = 1
    game.phase = 'trade_response'
    game.current = responder
    game.trade_offer = {'owner': owner, 'recipient': responder, 'give': {'ore': 2}, 'receive': {'grain': 1}}
    view = Observation.from_game(game, responder)
    bot = _make_stub_fix()
    assert bot.choose(view, responder) == {'type': 'reject_trade'}


def test_predeclared_dev_config_passes_power_gate():
    cfg = json.loads((ROOT / 'experiments' / 'va-t9-fix-self-screen.json').read_text())
    report = check_design(cfg)
    assert report['family_pass_probability'] >= report['power'], report


def test_predeclared_dev_seed_block_disjoint_from_all_other_manifests():
    target_path = ROOT / 'experiments' / 'va-t9-fix-self-screen.json'
    cfg = json.loads(target_path.read_text())
    lo = cfg['panels'][0]['seed']
    hi = lo + cfg['seeds_per_panel'] - 1

    def extract_intervals(obj, default_n=None):
        intervals = []
        if isinstance(obj, dict):
            n_here = obj.get('seeds_per_panel', default_n)
            seeds = obj.get('seeds')
            if isinstance(seeds, list) and len(seeds) == 2 and all(isinstance(x, int) for x in seeds):
                intervals.append((seeds[0], seeds[0] + seeds[1] - 1))
            if isinstance(obj.get('split'), dict):
                for sv in obj['split'].values():
                    if isinstance(sv, list) and len(sv) == 2 and all(isinstance(x, int) for x in sv):
                        intervals.append((sv[0], sv[0] + sv[1] - 1))
            if isinstance(obj.get('panels'), list) and isinstance(n_here, int):
                for panel in obj['panels']:
                    if isinstance(panel, dict) and isinstance(panel.get('seed'), int):
                        intervals.append((panel['seed'], panel['seed'] + n_here - 1))
            if isinstance(obj.get('fresh_seeds'), list) and isinstance(n_here, int):
                for s in obj['fresh_seeds']:
                    if isinstance(s, int):
                        intervals.append((s, s + n_here - 1))
            for k, v in obj.items():
                if k not in ('seeds', 'split', 'panels', 'fresh_seeds'):
                    intervals.extend(extract_intervals(v, n_here))
        elif isinstance(obj, list):
            for item in obj:
                intervals.extend(extract_intervals(item, default_n))
        return intervals

    for manifest in sorted((ROOT / 'experiments').glob('*.json')):
        if manifest == target_path:
            continue
        other = json.loads(manifest.read_text())
        for olo, ohi in extract_intervals(other):
            assert hi < olo or lo > ohi, (
                f'seed block {lo}..{hi} overlaps {manifest.name} ({olo}..{ohi})'
            )
