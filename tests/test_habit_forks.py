"""Trigger detectors, instance resolution and common random numbers of the habit-fork diagnostic
(tools/openhex/habit_forks.py, scripts/habit_forks_crl.py, experiments/habit-forks-crl-v1.json).

Hand-built native states only: no weights, no OpenHex reference and no catanrl are needed.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.tactical import public_projection  # noqa: E402
from tools.openhex import habit_forks as hf  # noqa: E402

DECL = ROOT / 'experiments' / 'habit-forks-crl-v1.json'
B, L, W, G, O = Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE


def _path(board, start, n):
    """A simple path of ``n`` edges from ``start`` (depth-first over the board graph)."""
    def walk(v, seen, edges):
        if len(edges) == n:
            return edges
        for u in sorted(board.neighbors[v]):
            if u not in seen:
                found = walk(u, seen | {u}, edges + [(min(u, v), max(u, v))])
                if found:
                    return found
        return None
    return walk(start, {start}, [])


def game_with(hand, roads=0, settlement=True, seed=7):
    game = Game.new(list('abcd'), seed)
    game.phase, game.current, game.turn = 'actions', 0, 10
    game.deck = ['knight'] * 5
    p = game.players[0]
    start = 0
    if settlement:
        p.settlements.add(start)
    p.roads.update(_path(game.board, start, roads) or [])
    for r in Resource:
        p.resources[r] = hand.get(r, 0)
    return game


def view_of(game):
    return Observation.from_game(game, 0)


# ------------------------------------------------------------------------------------------------- H1
def test_h1_near_city_one_card_short_with_a_settlement():
    assert hf.h1_near_city(view_of(game_with({O: 2, G: 2, W: 1})), 0)


def test_h1_not_when_city_affordable_two_short_no_settlement_or_no_buy():
    assert not hf.h1_near_city(view_of(game_with({O: 3, G: 2, W: 1})), 0)       # city affordable
    assert not hf.h1_near_city(view_of(game_with({O: 1, G: 2, W: 1})), 0)       # two cards short
    assert not hf.h1_near_city(view_of(game_with({O: 2, G: 2, W: 1}, settlement=False)), 0)
    assert not hf.h1_near_city(view_of(game_with({O: 2, G: 2})), 0)             # cannot buy (no wool)


# ------------------------------------------------------------------------------------------------- H2
def test_h2_hoard_converts_to_city_through_a_bank_trade():
    game = game_with({O: 2, G: 2, W: 4})
    view = view_of(game)
    plans = hf.h2_hoard_plans(view, 0, public_projection(view), {W: 4})
    assert [{'type': 'bank_trade', 'give': 'wool', 'receive': 'ore'}, {'type': 'build_city', 'vertex': 0}] in plans
    assert all(p[0]['give'] == 'wool' for p in plans)


def test_h2_needs_the_hoard_on_two_turns_and_one_trade():
    game = game_with({O: 2, G: 2, W: 4})
    view = view_of(game)
    world = public_projection(view)
    assert hf.h2_hoard_plans(view, 0, world, {W: 2}) == []       # held < 3 at the previous turn
    assert hf.h2_hoard_plans(view, 0, world, None) == []         # no previous turn
    game2 = game_with({O: 1, G: 2, W: 4})                         # two short: one trade cannot complete it
    view2 = view_of(game2)
    assert hf.h2_hoard_plans(view2, 0, public_projection(view2), {W: 4}) == []
    game3 = game_with({O: 2, G: 2, W: 3})                         # 4:1 rate, only 3 wool: no trade
    view3 = view_of(game3)
    assert hf.h2_hoard_plans(view3, 0, public_projection(view3), {W: 3}) == []


# ------------------------------------------------------------------------------------------------- H3
def test_h3_city_plans_only_when_affordable():
    assert hf.h3_city_plans(view_of(game_with({O: 3, G: 2})), 0) == [[{'type': 'build_city', 'vertex': 0}]]
    assert hf.h3_city_plans(view_of(game_with({O: 2, G: 2})), 0) == []


# ------------------------------------------------------------------------------------------------- H4
def test_h4_one_road_takes_longest_road():
    game = game_with({B: 1, L: 1}, roads=4)
    view = view_of(game)
    plans = hf.h4_claim_plans(view, 0, public_projection(view))
    assert plans and all(len(p) == 1 and p[0]['type'] == 'build_road' for p in plans)
    for p in plans:
        w = game.clone()
        w.apply(0, p[0])
        assert w.longest_road_holder == 0


def test_h4_with_a_bank_trade_and_not_when_out_of_reach():
    game = game_with({L: 1, O: 4}, roads=4)
    view = view_of(game)
    plans = hf.h4_claim_plans(view, 0, public_projection(view))
    assert plans and plans[0][0] == {'type': 'bank_trade', 'give': 'ore', 'receive': 'brick'}
    assert plans[0][1]['type'] == 'build_road'
    short = game_with({B: 1, L: 1}, roads=2)                        # 2 + 1 < 5 even with every road affordable
    view = view_of(short)
    assert hf.h4_claim_plans(view, 0, public_projection(view)) == []
    poor = game_with({}, roads=4)                                   # nothing to build or trade with
    view = view_of(poor)
    assert hf.h4_claim_plans(view, 0, public_projection(view)) == []


def test_h4_not_when_we_hold_it_or_a_rival_is_longer():
    game = game_with({B: 3, L: 3}, roads=5)
    game._update_longest_road()
    assert game.longest_road_holder == 0
    view = view_of(game)
    assert hf.h4_claim_plans(view, 0, public_projection(view)) == []
    rival = game_with({B: 3, L: 3}, roads=4)
    opp = rival.players[2]
    ours = {v for e in rival.players[0].roads for v in e} | {0}
    for start in range(len(rival.board.neighbors) - 1, 0, -1):
        path = _path(rival.board, start, 8)
        if path and not ours & {v for e in path for v in e} and not ours & set(rival.board.neighbors[start]):
            break
    opp.settlements.add(start)
    opp.roads.update(path)
    rival._update_longest_road()
    assert hf._road_lengths(rival)[2] >= 7       # we need >= 4 more roads to pass it
    assert rival.longest_road_holder == 2
    view = view_of(rival)
    assert hf.h4_claim_plans(view, 0, public_projection(view)) == []   # needs 5 more roads, max 3


# ------------------------------------------------------------------------------------------------- H5
def test_h5_road_where_catanrl_ends():
    view = view_of(game_with({B: 1, L: 1}, roads=1))
    road = {'type': 'build_road', 'edge': [1, 2]}
    assert hf.h5_road_crl_ends(view, road, {'type': 'endTurn'})
    assert not hf.h5_road_crl_ends(view, road, {'type': 'buildRoad'})
    assert not hf.h5_road_crl_ends(view, {'type': 'end_turn'}, {'type': 'endTurn'})
    assert not hf.h5_road_crl_ends(view, road, None)


# ------------------------------------------------------------------------------------------------- resolution
def _trunk(cands, recs):
    return {'candidates': cands, 'records': [dict(index=i, turn=t, type=k, lr_us=lr) for i, t, k, lr in recs]}


def test_resolve_turn_level_conditions():
    h3 = {'habit': 'H3', 'index': 5, 'turn': 9}
    # Release 14 trades, then builds the city: not a skipped city.
    assert hf.resolve(_trunk([h3], [(5, 9, 'bank_trade', False), (6, 9, 'build_city', False),
                                     (7, 9, 'end_turn', False)])) == []
    assert hf.resolve(_trunk([h3], [(5, 9, 'bank_trade', False), (6, 9, 'end_turn', False)])) == [h3]
    h2 = {'habit': 'H2', 'index': 5, 'turn': 9, 'build_kinds': ['build_city']}
    assert hf.resolve(_trunk([h2], [(5, 9, 'build_settlement', False), (6, 9, 'end_turn', False)])) == []
    assert hf.resolve(_trunk([h2], [(5, 9, 'buy_development', False), (6, 9, 'end_turn', False)])) == [h2]
    h4 = {'habit': 'H4', 'index': 5, 'turn': 9}
    assert hf.resolve(_trunk([h4], [(5, 9, 'build_road', False), (6, 9, 'end_turn', True)])) == []
    assert hf.resolve(_trunk([h4], [(5, 9, 'build_road', False), (6, 9, 'end_turn', False)])) == [h4]
    assert hf.resolve(_trunk([h4], [(5, 9, 'build_road', False)])) == []          # the turn never ended
    h1 = {'habit': 'H1', 'index': 5, 'turn': 9}
    assert hf.resolve(_trunk([h1], [(5, 9, 'end_turn', False)])) == [h1]


# ------------------------------------------------------------------------------------------------- forks
def test_split_rng_keeps_dice_aligned_across_arms():
    a, b = hf.SplitRng(123), hf.SplitRng(123)
    b.choice([1, 2, 3])            # the buy arm draws a development card
    b.choice(['x', 'y'])           # and a steal
    assert [a.randint(1, 6) for _ in range(50)] == [b.randint(1, 6) for _ in range(50)]
    assert hf.fork_seed(1, 0, 5, 'H1', 0) == hf.fork_seed(1, 0, 5, 'H1', 0) != hf.fork_seed(1, 0, 5, 'H1', 1)


def test_hook_forces_the_plan_then_hands_back():
    class Inner:
        def choose(self, view, seat):
            return {'type': 'end_turn'}

    class P:
        observe = False
        fork = {'index': 3, 'forced': [{'type': 'build_city', 'vertex': 0}]}
        forced_ok, forced_failed, index = [], None, 3

    probe = P()
    hook = hf.Hook(Inner(), probe)
    view = view_of(game_with({O: 3, G: 2}))
    assert hook.choose(view, 0) == {'type': 'build_city', 'vertex': 0}
    probe.index = 4
    assert hook.choose(view, 0) == {'type': 'end_turn'}
    assert probe.forced_ok == [0] and probe.forced_failed is None
    probe.index, probe.fork = 3, {'index': 3, 'forced': [{'type': 'build_city', 'vertex': 99}]}
    hook.choose(view, 0)
    assert probe.forced_failed == {'step': 0, 'phase': 'actions'}


# ------------------------------------------------------------------------------------------------- declaration
def test_declaration():
    from scripts.habit_forks_crl import HABITS, validate
    config = json.loads(DECL.read_text())
    validate(config)
    assert config['analysis']['gate'] == 'none (descriptive)'
    assert set(HABITS) <= set(config['habits'])
    assert config['candidate'] == hf.R14_SPEC and config['opponents'] == [hf.CATANRL_SPEC] * 3
    first, count = config['split']['main']
    lo, hi = first, first + count - 1
    for a, b in ((16500000, 16540000), (16700000, 16710100)):
        assert hi < a or lo > b
    s_first, s_count = config['split']['smoke']
    assert s_first + s_count <= first
