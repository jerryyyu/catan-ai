"""D3 card -> bank/port trades -> build plans (src/catan_ai/devcard_trades.py) and the predeclared screen
(experiments/d3-card-trade-dev.json): registry, plan shapes, no needed card traded away, step-by-step legality,
D3 off equals Release 14, the information boundary and the declaration.

Pure tests run on the native engine only. Game tests need NumPy and the local P1 and t12s weights; the Release 13/14
tests also need torch and ``checkpoints/u158.npz`` (never committed)."""
import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import devcard_planner as dc  # noqa: E402
from catan_ai import devcard_trades as dt  # noqa: E402
from catan_ai.engine import COSTS, Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('p1', 't12s'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local P1 + t12s weights')
DECL = ROOT / 'experiments' / 'd3-card-trade-dev.json'
R14 = 'planner_hybrid_158k_d12'
D3 = 'planner_hybrid_158k_d123'


def base():
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
    return type('T12sET', (OpenHexTunedP1T12sPlanner,), {'E': True, 'T': True})


def _actions_state(seed=7, turn=8):
    """A native game advanced by seeded random setup and roll/end-turn play to an actions phase at ``turn``."""
    game = Game.new([f'p{s}' for s in range(4)], seed)
    rng = random.Random(seed)
    while not (game.phase == 'actions' and game.turn >= turn):
        seat = game.current
        acts = [a for a in game.legal_actions(seat) if a['type'] != 'offer_trade']
        quick = [a for a in acts if a['type'] in ('end_turn', 'roll')]
        game.apply(seat, quick[0] if quick else rng.choice(acts))
    return game, game.current


def _hand(**counts):
    return {r: counts.get(r.value, 0) for r in Resource}


def _replay(world, seat, plan, deck=True):
    """Apply ``plan`` step by step, asserting each step is legal (a final purchase: public deck and affordability)."""
    g = world.clone()
    for i, a in enumerate(plan):
        if a['type'] == 'buy_development':
            assert i == len(plan) - 1 and deck and g.players[seat].can_afford('development')
            return g
        assert a in g.legal_actions(seat), (i, a, plan)
        g.apply_trusted(seat, a)
    return g


def _check_plan(world, seat, plan):
    """Legal step by step, and no trade gives away a card the plan's target needs."""
    assert plan[0]['type'] == 'play_development' and plan[0]['card'] in dt.TRADE_PLAYS
    trades, last = plan[1:-1], plan[-1]
    assert 1 <= len(trades) <= dt.TRADE_STEPS and all(t['type'] == 'bank_trade' for t in trades)
    target = {'build_city': 'city', 'build_settlement': 'settlement', 'buy_development': 'development'}[last['type']]
    g = _replay(world, seat, plan[:-1])
    have = g.players[seat].resources
    cost = COSTS[target]
    for t in trades:
        assert have[Resource(t['give'])] >= cost.get(Resource(t['give']), 0), plan
        assert cost.get(Resource(t['receive']), 0) > 0, plan
    assert g.players[seat].can_afford(target)
    _replay(world, seat, plan)


# ------------------------------------------------------------------------------------------------ pure
def test_registry_switches_and_never_served():
    from catan_ai import api, hybrid_serving
    from catan_ai.bots import DEVCARD, DEVCARD_TRADES
    from tools.openhex import decide_counted as counted
    assert DEVCARD_TRADES == dt.NAMES == {D3: 'D1+D2+D3'} and DEVCARD[R14] == 'D1+D2'
    assert D3 not in hybrid_serving.RELEASES and D3 not in api.CHECKPOINT_POLICIES
    assert dt.TRADE_STEPS == 3 and dt.TARGETS == ('city', 'settlement', 'development')
    assert counted.D3_POLICY == D3 and counted.seat_policy('make_d3_seat', counted.R14_STEM) == D3
    assert counted.seat_policy('make_d3_seat', 'checkpoints/value_tiles_va_t9') is None
    with pytest.raises(ValueError):
        counted.make_d3_seat(client=None, color='red', seed=0, arg='checkpoints/value_tiles_va_t9')

    class Base:
        pass
    cls = dt.compose(Base, 'D1+D2+D3')
    assert cls.D1 and cls.D2 and cls.D3 and issubclass(cls, dc.DevCardMixin)
    assert not dt.compose(Base, 'D1+D2').D3
    with pytest.raises(ValueError):
        dt.compose(Base, 'D1+D3')     # D3 extends D2's play plans
    with pytest.raises(ValueError):
        dt.compose(Base, 'D4')


def test_completions_are_shortest_and_keep_the_targets_cards():
    rates = {r: 4 for r in Resource}
    city = COSTS['city']
    one = dt.completions(_hand(ore=2, grain=2, wool=4), city, rates)
    assert one == [[{'type': 'bank_trade', 'give': 'wool', 'receive': 'ore'}]]
    two = dt.completions(_hand(ore=2, grain=1, wool=8, brick=4), city, rates)
    assert {tuple(t['give'] for t in seq) for seq in two} == {('wool', 'wool'), ('wool', 'brick'),
                                                               ('brick', 'wool')}
    assert all(len(seq) == 2 for seq in two)
    # ore and grain are the city's: 7 ore can never pay for the missing grain below the 3 the city needs
    assert dt.completions(_hand(ore=6, grain=1), city, rates) == []
    assert dt.completions(_hand(ore=7, grain=1), city, rates) == [
        [{'type': 'bank_trade', 'give': 'ore', 'receive': 'grain'}]]
    assert dt.completions(_hand(ore=0, grain=0, wool=19), city, rates) == []      # five short > TRADE_STEPS
    assert dt.completions(_hand(ore=3, grain=2), city, rates) == []               # already affordable
    port = dict(rates, **{Resource.BRICK: 2})
    assert dt.completions(_hand(ore=2, grain=2, brick=2), city, port) == [
        [{'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}]]


def test_sheep_monopoly_then_trades_then_city():
    """The 4ac48aee shape: monopoly on wool brings a pile of wool; two 4:1 trades complete a city on every owned
    settlement. Every D3 plan is legal step by step and keeps the target's cards."""
    game, seat = _actions_state()
    game.players[seat].resources = _hand(ore=2, grain=1)
    for other in range(4):
        if other != seat:
            game.players[other].resources[Resource.WOOL] = 4
    game.players[seat].development = [('monopoly', game.turn - 1)]
    play = {'type': 'play_development', 'card': 'monopoly', 'resource': 'wool'}
    rates = game.trade_rates(seat)
    plans = dt.card_trade_plans(game, seat, play, rates, deck=True)
    cities = [p for p in plans if p[-1]['type'] == 'build_city']
    assert {p[-1]['vertex'] for p in cities} == set(game.players[seat].settlements)
    for p in cities:
        assert p[0] == play and len(p) == 2 + 2
        assert sorted((t['give'], t['receive']) for t in p[1:-1]) == [('wool', 'grain'), ('wool', 'ore')]
    for p in plans:
        _check_plan(game, seat, p)
    assert game.players[seat].resources[Resource.WOOL] == 0      # the world is not modified


def test_small_yield_choice_completes_a_city_after_a_trade():
    """Codex's 16160004 shape: monopoly grain yields only two cards; one brick -> ore trade completes the city."""
    game, seat = _actions_state(seed=11)
    game.players[seat].resources = _hand(ore=2, brick=4)
    for other in range(4):
        if other != seat:
            game.players[other].resources = _hand()
    game.players[(seat + 1) % 4].resources[Resource.GRAIN] = 2
    game.players[seat].development = [('monopoly', game.turn - 1)]
    play = {'type': 'play_development', 'card': 'monopoly', 'resource': 'grain'}
    plans = dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=True)
    want = [play, {'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}]
    assert any(p[:-1] == want and p[-1]['type'] == 'build_city' for p in plans)
    for p in plans:
        _check_plan(game, seat, p)


def test_year_of_plenty_settlement_and_purchase_and_the_deck():
    game, seat = _actions_state(seed=3)
    game.players[seat].resources = _hand(ore=5)
    game.players[seat].development = [('year_of_plenty', game.turn - 1)]
    play = {'type': 'play_development', 'card': 'year_of_plenty', 'resources': ['grain', 'wool']}
    plans = dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=True)
    # grain+wool+5 ore affords a card already: D2's [play, buy] covers it, D3 adds no purchase
    assert not any(p[-1]['type'] == 'buy_development' for p in plans)
    play = {'type': 'play_development', 'card': 'year_of_plenty', 'resources': ['grain', 'grain']}
    plans = dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=True)
    buys = [p for p in plans if p[-1]['type'] == 'buy_development']
    # grain stays at the card's one (2 - 1 < 4); ore pays 4 of its 5
    assert buys == [[play, {'type': 'bank_trade', 'give': 'ore', 'receive': 'wool'}, dict(dc.BUY)]]
    assert not any(p[-1]['type'] == 'buy_development'
                   for p in dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=False))
    for p in plans:
        _check_plan(game, seat, p)


def _with_settlement_spot(seed):
    """An actions-phase state where the seat, given a settlement's cards, has a legal spot (roads granted as needed)."""
    game, seat = _actions_state(seed=seed, turn=12)
    rng = random.Random(seed)
    for _ in range(8):
        game.players[seat].resources = _hand(brick=1, lumber=1, wool=1, grain=1)
        if any(a['type'] == 'build_settlement' for a in game.legal_actions(seat)):
            return game, seat
        roads = [a for a in game.legal_actions(seat) if a['type'] == 'build_road']
        if not roads:
            return None
        game.apply(seat, rng.choice(roads))
    return None


def test_settlement_plans_cover_every_legal_spot():
    found = next(f for f in map(_with_settlement_spot, range(40)) if f is not None)
    world, seat = found
    world.players[seat].resources = _hand(brick=1, lumber=1, wool=9)
    world.players[seat].development = [('year_of_plenty', world.turn - 1)]
    play = {'type': 'play_development', 'card': 'year_of_plenty', 'resources': ['ore', 'ore']}
    plans = dt.card_trade_plans(world, seat, play, world.trade_rates(seat), deck=True)
    settles = [p for p in plans if p[-1]['type'] == 'build_settlement']
    assert settles
    after = world.clone()
    after.apply_trusted(seat, play)
    for trades in dt.completions(after.players[seat].resources, COSTS['settlement'], world.trade_rates(seat)):
        g = after.clone()
        for t in trades:
            g.apply_trusted(seat, t)
        spots = [a for a in g.legal_actions(seat) if a['type'] == 'build_settlement']
        assert {json.dumps(p[-1]) for p in settles if p[1:-1] == trades} == {json.dumps(a) for a in spots}
    for p in plans:
        _check_plan(world, seat, p)


def test_random_states_every_plan_is_legal_and_keeps_needed_cards():
    rng = random.Random(4)
    checked = 0
    for seed in range(20):
        game, seat = _actions_state(seed=100 + seed, turn=6 + seed % 10)
        hand = {r: rng.randrange(0, 6) for r in Resource}
        game.players[seat].resources = hand
        for other in range(4):
            if other != seat:
                game.players[other].resources = {r: rng.randrange(0, 4) for r in Resource}
        game.players[seat].development = [('monopoly', game.turn - 1), ('year_of_plenty', game.turn - 1)]
        for play in [a for a in game.legal_actions(seat) if a['type'] == 'play_development']:
            for p in dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=True):
                _check_plan(game, seat, p)
                checked += 1
    assert checked > 50


def test_4ac48aee_wool_monopoly_three_trades_then_city():
    """The ladder hand: 2 ore and 3 lumber, a monopoly on wool bringing 16; three 4:1 wool trades (two grain, one
    ore) complete a city on each settlement. Needs TRADE_STEPS >= 3."""
    game, seat = _actions_state()
    game.players[seat].resources = _hand(ore=2, lumber=3)
    others = [s for s in range(4) if s != seat]
    for other, n in zip(others, (6, 5, 5)):
        game.players[other].resources[Resource.WOOL] = n
    game.players[seat].development = [('monopoly', game.turn - 1)]
    play = {'type': 'play_development', 'card': 'monopoly', 'resource': 'wool'}
    plans = dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=True)
    cities = [p for p in plans if p[-1]['type'] == 'build_city']
    assert {p[-1]['vertex'] for p in cities} == set(game.players[seat].settlements)
    for p in cities:
        assert sorted((t['give'], t['receive']) for t in p[1:-1]) == [
            ('wool', 'grain'), ('wool', 'grain'), ('wool', 'ore')]
    for p in plans:
        _check_plan(game, seat, p)


class _Stub:
    """A planner base whose fixed pick is ``plan`` (when its first step is legal) on the live game's world."""

    def __init__(self, game, plan):
        self.game, self.plan, self.picks = game, plan, 0

    def _world(self, view):
        return self.game.clone()

    def _pick(self, view, seat, fixed=True):
        self.picks += 1
        return list(self.plan) if self.plan[0] in view.actions else []

    def choose(self, view, seat):
        pick = self._pick(view, seat)
        return pick[0] if pick else {'type': 'end_turn'}


def _stub_bot(game, plan, switches='D1+D2+D3'):
    return dt.compose(_Stub, switches)(game, plan)


def _wool_monopoly_city():
    game, seat = _actions_state()
    game.players[seat].resources = _hand(ore=2, lumber=3)
    for other, n in zip([s for s in range(4) if s != seat], (6, 5, 5)):
        game.players[other].resources[Resource.WOOL] = n
    game.players[seat].development = [('monopoly', game.turn - 1)]
    play = {'type': 'play_development', 'card': 'monopoly', 'resource': 'wool'}
    plan = next(p for p in dt.card_trade_plans(game, seat, play, game.trade_rates(seat), deck=True)
                if p[-1]['type'] == 'build_city')
    return game, seat, plan


def test_chosen_card_trade_plan_is_followed_to_the_build():
    game, seat, plan = _wool_monopoly_city()
    bot = _stub_bot(game, plan)
    played = []
    for _ in range(len(plan)):
        view = Observation.for_policy(game, seat, bot)
        action = bot.choose(view, seat)
        assert action in view.legal_actions(seat)
        played.append(action)
        game.apply(seat, action)
    assert played == plan and len(plan) == 5
    assert plan[-1]['vertex'] in game.players[seat].cities
    assert bot.picks == 1          # every step after the play came from the stored plan, not a new pick
    assert {k: bot.dev_stats[k] for k in ('d3_chosen', 'd3_followed', 'd3_completed', 'd3_dropped')} == {
        'd3_chosen': 1, 'd3_followed': 4, 'd3_completed': 1, 'd3_dropped': 0}
    assert bot._trade_plan is None


def test_card_trade_plan_is_dropped_once_a_step_turns_illegal():
    game, seat, plan = _wool_monopoly_city()
    bot = _stub_bot(game, plan)
    view = Observation.for_policy(game, seat, bot)
    game.apply(seat, bot.choose(view, seat))                   # the monopoly
    view = Observation.for_policy(game, seat, bot)
    game.apply(seat, bot.choose(view, seat))                   # first trade, followed
    assert bot.dev_stats['d3_followed'] == 1
    game.players[seat].resources[Resource.WOOL] = 4            # the remainder no longer replays
    view = Observation.for_policy(game, seat, bot)
    action = bot.choose(view, seat)
    assert action == {'type': 'end_turn'}                      # the release (stub) decides
    assert bot.dev_stats['d3_dropped'] == 1 and bot._trade_plan is None and bot.picks == 2


def test_stale_plan_is_dropped_on_a_new_turn_and_d3_off_never_stores():
    game, seat, plan = _wool_monopoly_city()
    bot = _stub_bot(game, plan)
    view = Observation.for_policy(game, seat, bot)
    game.apply(seat, bot.choose(view, seat))
    assert bot._trade_plan is not None
    bot._trade_plan = (bot._trade_plan[0] - 1,) + bot._trade_plan[1:]
    view = Observation.for_policy(game, seat, bot)
    bot.choose(view, seat)
    assert bot.dev_stats['d3_followed'] == 0 and bot.picks == 2
    game, seat, plan = _wool_monopoly_city()
    off = _stub_bot(game, plan, 'D1+D2')
    view = Observation.for_policy(game, seat, off)
    assert off.choose(view, seat) == plan[0] and off._trade_plan is None


# ------------------------------------------------------------------------------------------------ games
def play(policies, seed, max_decisions=3000, on_decision=None):
    game = Game.new([f'p{s}' for s in range(4)], seed)
    trace = []
    while game.winner is None and len(trace) < max_decisions:
        seat = game.current
        view = Observation.for_policy(game, seat, policies[seat])
        action = policies[seat].choose(view, seat)
        if on_decision is not None:
            on_decision(game, seat, view, action)
        trace.append((seat, view.phase, json.dumps(action, sort_keys=True)))
        game.apply(seat, action)
    return game, trace


@needs_model
@pytest.mark.parametrize('seed', [21, 33])
def test_d3_off_is_d12_action_for_action(seed):
    a = [dc.compose(base(), 'D1+D2')(random.Random(seed * 17 + s + 1)) for s in range(4)]
    b = [dt.compose(base(), 'D1+D2')(random.Random(seed * 17 + s + 1)) for s in range(4)]
    g1, t1 = play(a, seed)
    g2, t2 = play(b, seed)
    assert t1 == t2 and g1.winner == g2.winner
    assert all(p.dev_stats['d3_plans'] == 0 for p in b)


@needs_model
def test_d3_plans_join_the_scored_menu_and_play_legal_moves():
    """D3 on: every D3 plan is legal on the card-counted world and keeps the target's cards; the choice is legal."""
    seen = {'plans': 0}

    def check(game, seat, view, action):
        if action['type'] != 'offer_trade':
            assert action in view.legal_actions(seat), action
        if view.phase == 'actions' and any(a['type'] == 'play_development' and a['card'] in dt.TRADE_PLAYS
                                           for a in view.actions):
            probe = dt.compose(base(), 'D1+D2+D3')(random.Random(1))
            world = probe._world(view)
            plans = probe._play_plans(view, seat)
            new = [p for p in plans if len(p) > 2 and p[1]['type'] == 'bank_trade']
            for p in new:
                _check_plan(world, seat, p)
            seen['plans'] += len(new)
            scored = probe._score_sequences(view, seat, new)
            assert len(scored) == len(new) and all(v == v for _, v, _ in scored)
    for seed in (12, 13, 14, 15):
        pol = [dt.compose(base(), 'D1+D2+D3')(random.Random(seed * 17 + s + 1)) for s in range(4)]
        play(pol, seed, on_decision=check)
    assert seen['plans'] > 0, seen


@needs_model
def test_d3_plans_read_public_information_and_our_hand_only():
    """Redealing opponents' hidden hands at equal counts changes no D3 plan (the world is card-counted)."""
    rng = random.Random(9)
    changed = d3 = 0
    for seed in (40, 41, 42, 43, 44, 45):
        game, seat = _actions_state(seed=seed, turn=10)
        game.players[seat].development = [('monopoly', game.turn - 1), ('year_of_plenty', game.turn - 1)]
        game.players[seat].resources = _hand(ore=2, grain=1, wool=3, brick=2)
        probe = dt.compose(base(), 'D1+D2+D3')(random.Random(1))
        view = Observation.for_policy(game, seat, probe)
        hidden = deepcopy(game)     # with its public history (Game.clone drops events)
        seats = [s for s in range(4) if s != seat]
        pool = [r for s in seats for r, n in hidden.players[s].resources.items() for _ in range(n)]
        rng.shuffle(pool)
        for s in seats:
            n = sum(hidden.players[s].resources.values())
            hidden.players[s].resources = {r: pool[:n].count(r) for r in Resource}
            pool = pool[n:]
        v2 = Observation.for_policy(hidden, seat, probe)
        changed += any(hidden.players[s].resources != game.players[s].resources for s in seats)
        plans = probe._play_plans(view, seat)
        assert plans == dt.compose(base(), 'D1+D2+D3')(random.Random(1))._play_plans(v2, seat)
        d3 += sum(len(p) > 2 and p[1]['type'] == 'bank_trade' for p in plans)
    assert changed >= 4 and d3 > 0


# ------------------------------------------------------------------------------------------------ Release 14
def _r13_ready():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return (ROOT / 'checkpoints' / 'u158.npz').exists() and HAVE_WEIGHTS


needs_r13 = pytest.mark.skipif(not _r13_ready(), reason='needs torch, numpy and the local Release 13 weights')


@needs_r13
def test_d3_composes_with_the_served_planner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from catan_ai import hybrid_serving as hs
    from catan_ai.bots import make_policy
    from scripts.joint_rank import ServingPlanner
    policy = make_policy(D3, 1)
    assert isinstance(policy, ServingPlanner) and isinstance(policy, dt.CardTradeMixin)
    assert policy.joint_sha256 == hs.RELEASES[hs.PRIMARY][1] and policy.cfg == hs.PICKER
    assert policy.admission_identity()['devcard'] == 'D1+D2+D3'
    r14 = make_policy(R14, 1)
    assert not isinstance(r14, dt.CardTradeMixin)
    assert {k: v for k, v in policy.admission_identity().items() if k != 'devcard'} == {
        k: v for k, v in r14.admission_identity().items() if k != 'devcard'}


# ------------------------------------------------------------------------------------------------ declaration
def test_declaration_fields_gate_and_power():
    from tools.openhex.arena import check_power
    cfg = json.loads(DECL.read_bytes())
    assert cfg['kind'] == 'openhex-arena' and cfg['role'] == 'dev' and cfg['status'] in ('predeclared', 'ready')
    d3 = 'plugin:tools.openhex.decide_counted:make_d3_seat:checkpoints/u158'
    r14 = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
    greedy = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
    seats = {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}
    assert seats == {'crl-arm': (d3, [greedy] * 3), 'crl-ctl': (r14, [greedy] * 3),
                     'prod-arm': (d3, [r14] * 3), 'prod-ctl': (r14, [r14] * 3)}
    assert cfg['multiplicity'] == 1 and cfg['analysis']['alpha'] == pytest.approx(.05)
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert gate['min_point'] == 0.01 and gate['min_lcb'] == 0.0 and gate['alternative'] > gate['min_point']
    assert [r['field'] for r in cfg['reported']] == ['F-prod']
    assert cfg['power']['power'] >= 0.8 and cfg['power']['alternative_effect'] == gate['alternative']
    assert cfg['tiles_dtype'] == 'float32' and cfg['tiles_accel'] is True
    check_power(cfg)   # refuses an underpowered design


def test_declaration_seed_block_is_free_in_this_tree():
    cfg = json.loads(DECL.read_bytes())
    start, count = cfg['seeds']
    q = cfg['tiles_qualification']
    lo, hi = start, max(start + 4 * count - 1, q['seed'] + q['games'] - 1)
    assert hi < 16500000 or lo > 16540000      # clear of r15 / prior-cap
    sys.path.insert(0, str(ROOT / 'scripts'))
    import check_seed_blocks
    out = []
    for path in sorted((ROOT / 'experiments').glob('*.json')):
        if path.name != DECL.name:
            check_seed_blocks.declared(json.loads(path.read_bytes()), out, path.name)
    assert not [(a, b, s) for a, b, s in out if a <= hi and lo <= b]
