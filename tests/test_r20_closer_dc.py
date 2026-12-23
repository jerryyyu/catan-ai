"""Opt-in Release 20 closer / denial / belief / stop8 / dc variants (scripts/r20_closer_dc.py).

* closer: finds the win on constructed winnable states (city, bank trade then city, knight to Largest Army,
  Monopoly only at its lower-bound yield), never acts on non-winnable ones, respects the node cap, finds every win
  ``finish.winning_plan`` finds, and every plan it returns replays as a legal, winning engine sequence on the real game;
* denial fires only at its thresholds; the hidden-VP estimate and the belief-filled rows read public information only
  (outputs unchanged when opponents' hidden hands and development cards are redealt);
* the mixin: closer before the served move (offer-first gate included), denial on answers / offers / partners, stop8,
  flags off passes every decision through;
* arena routing of the three seat specs; with native weights and Cython: flags off replays the stock fast seat byte
  for byte, and arm C self-play runs every move through the engine."""
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts import r20_closer_dc as cd  # noqa: E402

STEM = 'checkpoints/value-c01vm'


def _actions_state(seed=11):
    """A seeded game after setup (first legal move each step), in the current player's action phase after a roll."""
    game = Game.new([f'p{i}' for i in range(4)], seed)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    while True:
        seat = game.current
        if game.phase == 'roll':
            game.apply(seat, {'type': 'roll'})
            continue
        if game.phase == 'actions':
            return game, seat
        game.apply(seat, game.legal_actions(seat)[0])


def _hand(game, seat, **n):
    for r in Resource:
        game.players[seat].resources[r] = n.get(r.value, 0)


def _vp_cards(game, seat, k):
    game.players[seat].development.extend([('victory_point', 0)] * k)


def _obs(game, seat):
    return Observation.from_game(game, seat)


def _cities(game, seat):
    p = game.players[seat]
    p.cities |= p.settlements
    p.settlements = set()


# ------------------------------------------------------------------------------------------------ age-aware belief
def test_age_model_is_the_declared_fit():
    assert cd.AGE_MULTIPLIERS[0] == 1.0
    assert [round(m, 3) for m in cd.AGE_MULTIPLIERS] == [1.0, 2.111, 3.093, 3.779, 4.182]
    ps = [cd.card_vp_probability(0.237, a) for a in (0, 1, 2, 3, 5, 6, 9, 10, 14, 15, 40)]
    assert ps == sorted(ps) and abs(ps[0] - 0.237) < 1e-12 and abs(ps[-1] - 0.565) < 1e-9
    assert cd.card_vp_probability(0.0, 20) == 0.0 and cd.card_vp_probability(1.0, 0) == 1.0


def _view(events, counts, seat=0, own=(), knights=(0, 0, 0, 0), points=(0, 0, 0, 0)):
    players = [SimpleNamespace(development=tuple(own) if s == seat else None, development_count=counts[s],
                               knights=knights[s], public_points=points[s]) for s in range(4)]
    return SimpleNamespace(seat=seat, events=tuple(events), players=players)


def _ev(seat, kind, **kw):
    return {'seat': seat, 'action': {'type': kind, **kw}}


def test_held_ages_fifo_and_padding():
    events = [_ev(1, 'buy_development'), _ev(1, 'end_turn'), _ev(1, 'end_turn'), _ev(1, 'buy_development'),
              _ev(1, 'end_turn'), _ev(1, 'play_development', card='knight'), _ev(2, 'end_turn'),
              _ev(2, 'buy_development'), _ev(0, 'buy_development')]
    ages = cd.held_ages(_view(events, counts=(1, 1, 3, 0)))
    assert ages == {1: [1], 2: [0, 0, 0], 3: []}   # FIFO play removed the oldest; 2 cards the history lacks are age 0
    assert cd.held_ages(_view(events, counts=(0, 0, 1, 0)))[1] == []


def test_unseen_pool_and_expected_cards():
    events = [_ev(1, 'play_development', card='monopoly'), _ev(2, 'play_development', card='knight')]
    view = _view(events, counts=(2, 2, 0, 0), own=('victory_point', 'road_building'), knights=(0, 0, 3, 1))
    pool = cd.unseen_pool(view)
    assert pool == (4, 10, 1, 2, 1)
    expected, p_any = cd.expected_cards(view, 1, pool=pool, ages=[0, 10])
    assert abs(sum(expected) - 2) < 1e-12
    q = 4 / 18
    p0, p1 = cd.card_vp_probability(q, 0), cd.card_vp_probability(q, 10)
    assert abs(expected[0] - (p0 + p1)) < 1e-12 and abs(p_any - (1 - (1 - p0) * (1 - p1))) < 1e-12
    assert abs(expected[1] / expected[3] - 10 / 2) < 1e-9   # non-VP mass in pool proportion
    assert cd.expected_cards(view, 1, pool=pool, ages=[]) == ((0.0,) * 5, 0.0)


@pytest.mark.parametrize('points,count,p,want', [
    (8, 0, 0.0, True), (9, 2, 0.0, True), (7, 1, 0.7, True), (7, 3, 0.95, True), (7, 1, 0.699, False),
    (7, 0, 1.0, False), (6, 4, 0.99, False)])
def test_threat_fires_only_at_the_thresholds(monkeypatch, points, count, p, want):
    view = _view([], counts=(0, count, 0, 0), points=(0, points, 0, 0))
    monkeypatch.setattr(cd, 'p_holds_vp', lambda v, s: p)
    assert cd.threat(view, 1) is want
    assert cd.threats(view, 0) == (frozenset({1}) if want else frozenset())


def _played_game(seed, turns=120):
    """HeuristicBot self-play to ``turns`` (or the end): a real history with purchases, plays and steals."""
    from catan_ai.bots import HeuristicBot
    game = Game.new([f'p{i}' for i in range(4)], seed)
    bots = [HeuristicBot(rng=random.Random(seed * 7 + i)) for i in range(4)]
    while game.winner is None and game.turn < turns:
        seat = game.current
        game.apply(seat, bots[seat].choose(Observation.from_game(game, seat, include_events=False), seat))
    return game


def _redeal_hidden(game, viewer, rng):
    """Opponents' hidden hands (totals kept) and development card types (counts and purchase turns kept)."""
    for s, p in enumerate(game.players):
        if s == viewer:
            continue
        total = sum(p.resources.values())
        p.resources = {r: 0 for r in Resource}
        for _ in range(total):
            p.resources[rng.choice(list(Resource))] += 1
        p.development = [(rng.choice(['victory_point', 'knight', 'monopoly']), t) for _, t in p.development]


def _public_rows(view, seat):
    """Rows encoded from ``seat``'s perspective on a world built from the view alone (public projection, counted
    hands, placeholder development cards: the card-counted world's construction)."""
    from catan_ai.card_planner import resource_estimates
    from catan_ai.encoding import encode_world
    from catan_ai.tactical import public_projection
    world = public_projection(view)
    est = resource_estimates(view.events)
    for s, player in enumerate(world.players):
        if s != view.seat:
            player.resources = {r: est[s][r] for r in Resource}
            player.development = [('knight', -1)] * view.players[s].development_count
    return [encode_world(world, seat)]


def test_belief_and_threat_read_public_information_only():
    pytest.importorskip('numpy')
    import numpy as np
    checked = 0
    for seed in (3, 5, 8, 13):
        game = _played_game(seed)
        viewer = game.current
        before = _obs(game, viewer)
        opponents = [s for s in range(4) if s != viewer and before.players[s].development_count]
        if not opponents:
            continue
        out = {s: (cd.expected_cards(before, s), cd.threat(before, s), cd.BeliefRows(before, s)(_public_rows(before, s)))
               for s in opponents}
        for k in range(3):
            _redeal_hidden(game, viewer, random.Random(seed * 100 + k))
            after = _obs(game, viewer)
            for s in opponents:
                exp, thr, rows = out[s]
                assert cd.expected_cards(after, s) == exp and cd.threat(after, s) == thr
                assert np.array_equal(cd.BeliefRows(after, s)(_public_rows(after, s)), rows)
            checked += 1
    assert checked >= 3


def test_fill_rows_with_placeholder_cards_is_the_stock_row():
    """Integer placeholders (all knights, P(VP) 0) reproduce ``encoding_v3`` exactly: the recomputed columns are the
    stock expressions; a fractional fill changes only the own-card and dependent belief columns."""
    np = pytest.importorskip('numpy')
    ev3 = cd._encoding_v3()
    game = _played_game(5)
    view = _obs(game, game.current)
    seat = next(s for s in range(4) if s != view.seat and view.players[s].development_count)
    rows = _public_rows(view, seat)
    stock = ev3.V3Rows(view, seat)
    h = view.players[seat].development_count
    assert np.array_equal(cd.fill_rows(rows, stock.ctx, (0, h, 0, 0, 0), 0.0), stock(rows))
    filled = cd.BeliefRows(view, seat)
    out = filled(rows)
    assert np.allclose(out[0, ev3.G0:ev3.G0 + 5], filled.expected)
    changed = np.flatnonzero(out[0] != stock(rows)[0])
    allowed = set(range(ev3.G0, ev3.G0 + 5)) | set(range(ev3.XP0, ev3.WIDTH))
    assert len(changed) and set(changed) <= allowed
    assert out[0, ev3.XP0 + ev3.P_VP] == pytest.approx(filled.p_vp)


# ------------------------------------------------------------------------------------------------ closer
def _closer_state(seed=11):
    game, seat = _actions_state(seed)
    _cities(game, seat)   # 2 cities = 4 public VP
    return game, seat


def test_closer_city_win():
    game, seat = _closer_state()
    _vp_cards(game, seat, 5)   # 9 true VP
    _hand(game, seat, grain=2, ore=3)
    p = game.players[seat]
    p.settlements, p.cities = {sorted(p.cities)[0]}, set(sorted(p.cities)[1:])   # 1 settlement + 1 city: 3 + 5 = 8
    _vp_cards(game, seat, 1)
    view = _obs(game, seat)
    assert cd.true_vp(view, seat) == 9
    plan, nodes, status = cd.closer_plan(view, seat)
    assert status == 'win' and plan[0]['type'] == 'build_city' and 1 <= nodes <= cd.NODE_CAP


def _settled_state(seed=11):
    """One settlement upgraded to a city (3 public VP) plus 5 VP cards: 8 true VP and a settlement to upgrade."""
    game, seat = _actions_state(seed)
    p = game.players[seat]
    first = sorted(p.settlements)[0]
    p.settlements.discard(first)
    p.cities.add(first)
    _vp_cards(game, seat, 5)
    return game, seat


def test_closer_bank_trade_then_city():
    game, seat = _settled_state()
    _vp_cards(game, seat, 1)   # 9 true VP
    _hand(game, seat, grain=2, ore=2, wool=4)   # one ore short: a 4:1 (or port) trade completes the city
    view = _obs(game, seat)
    assert not any(a['type'] == 'build_city' for a in view.actions)
    plan, _, status = cd.closer_plan(view, seat)
    assert status == 'win' and plan[0]['type'] == 'bank_trade' and plan[-1]['type'] == 'build_city'


def test_closer_knight_takes_largest_army():
    game, seat = _settled_state()   # 8 true VP
    p = game.players[seat]
    p.knights = 2
    p.development.append(('knight', 0))
    _hand(game, seat)
    game.turn = max(game.turn, 1)
    view = _obs(game, seat)
    plan, _, status = cd.closer_plan(view, seat)
    assert status == 'win' and plan == [{'type': 'play_development', 'card': 'knight'}]
    p.knights = 1   # 2 knights after playing: no Largest Army, no win
    plan, _, status = cd.closer_plan(_obs(game, seat), seat)
    assert not plan and status in ('bound', 'none')


def test_closer_monopoly_counts_only_its_lower_bound(monkeypatch):
    game, seat = _settled_state()
    _vp_cards(game, seat, 1)   # 9 true VP
    _hand(game, seat, grain=2, ore=1)
    game.players[seat].development.append(('monopoly', 0))
    game.turn = max(game.turn, 1)
    other = (seat + 1) % 4
    _hand(game, other, ore=5)   # the real hand; the closer may only use what public history proves
    view = _obs(game, seat)
    for proven, wins in ((2, True), (1, False)):
        low = [{r: 0 for r in Resource} for _ in range(4)]
        low[other][Resource.ORE] = proven
        low[seat] = dict(view.players[seat].resources)
        monkeypatch.setattr(cd, 'monopoly_lower_bounds', lambda v, low=low: low)
        plan, _, status = cd.closer_plan(view, seat)
        assert bool(plan) is wins
        if wins:
            assert plan[0] == {'type': 'play_development', 'card': 'monopoly', 'resource': 'ore'}
            assert plan[-1]['type'] == 'build_city'


def test_monopoly_lower_bounds_from_public_history():
    from types import SimpleNamespace as NS
    events = [
        {'seat': 1, 'action': {'type': 'roll'}, 'resource_deltas': [{}, {'ore': 3, 'grain': 1}, {}, {}],
         'counts': [0, 4, 0, 0]},
        {'seat': 2, 'action': {'type': 'steal', 'victim': 1}, 'counts': [0, 3, 1, 0]},   # unseen card left seat 1
        {'seat': 1, 'action': {'type': 'discard'}, 'counts': [0, 2, 1, 0]},
        {'seat': 1, 'action': {'type': 'bank_trade'}, 'resource_deltas': [{}, {'ore': -1, 'wool': 1}, {}, {}],
         'counts': [0, 2, 1, 0]},
    ]
    players = [NS(resources={r: 0 for r in Resource}, resource_count=0)] + [NS(resources=None, resource_count=c)
                                                                         for c in (2, 1, 0)]
    low = cd.monopoly_lower_bounds(NS(seat=0, events=tuple(events), players=players))
    assert low[1][Resource.ORE] == 0 and low[1][Resource.WOOL] == 1 and low[1][Resource.GRAIN] == 0
    events[2]['resource_deltas'] = [{}, {'grain': -1}, {}, {}]   # a discard we saw: exact
    low = cd.monopoly_lower_bounds(NS(seat=0, events=tuple(events), players=players))
    assert low[1][Resource.ORE] == 1 and low[2] == {r: 0 for r in Resource}


def test_the_ladder_fallback_snapshot_proves_no_opponent_card():
    """A non-strict ladder decision whose event stream fails sees one ``openhex_hands`` event: our exact hand and
    handSize / 5 of every resource per opponent. Those estimates are not proof, so Monopoly counts nothing there."""
    deltas = [{'ore': 2}, {r.value: 1.2 for r in Resource}, {r.value: .6 for r in Resource}, {}]
    event = {'seat': 0, 'action': {'type': 'openhex_hands'}, 'counts': [2, 6, 3, 0], 'resource_deltas': deltas}
    own = {r: 2 * (r == Resource.ORE) for r in Resource}
    players = [SimpleNamespace(resources=own if s == 0 else None, resource_count=n) for s, n in enumerate((2, 6, 3, 0))]
    low = cd.monopoly_lower_bounds(SimpleNamespace(seat=0, events=(event,), players=players))
    assert low[0] == own and all(n == 0 for hand in low[1:] for n in hand.values())


def test_closer_never_acts_on_non_winnable_states():
    game, seat = _settled_state()
    _hand(game, seat, grain=1, ore=1)
    assert cd.closer_plan(_obs(game, seat), seat)[2] == 'bound'   # 8 VP, 2 cards
    _vp_cards(game, seat, 1)
    _hand(game, seat, wool=3, ore=1)   # 9 VP and the bound lets 4 cards through, but nothing completes a VP
    plan, nodes, status = cd.closer_plan(_obs(game, seat), seat)
    assert plan == [] and status in ('none', 'cap') and nodes <= cd.NODE_CAP
    game2, seat2 = _actions_state()
    _hand(game2, seat2, grain=2, ore=3)
    assert cd.closer_plan(_obs(game2, seat2), seat2) == ([], 0, 'off')   # 2 VP: not triggered


def test_closer_respects_the_node_cap():
    game, seat = _settled_state()
    _vp_cards(game, seat, 1)
    _hand(game, seat, lumber=4, brick=4, wool=3, grain=1)
    view = _obs(game, seat)
    full = cd.closer_plan(view, seat)
    for cap in (1, 5, 20):
        plan, nodes, status = cd.closer_plan(view, seat, node_cap=cap)
        assert nodes <= cap
        if full[1] > cap:
            assert status == 'cap' and plan == []


def _boosted_states(seeds, per_game=6):
    """Real mid-game states (HeuristicBot histories) at our action phase with the mover boosted to 7-9 true VP by
    victory-point cards and a random hand: the closer's population, winnable or not."""
    out = []
    for seed in seeds:
        rng = random.Random(seed)
        game = _played_game(seed, turns=rng.randrange(40, 120))
        if game.winner is not None:
            continue
        while game.phase != 'actions' and game.winner is None:
            seat = game.current
            game.apply(seat, {'type': 'roll'} if game.phase == 'roll' else game.legal_actions(seat)[0])
        if game.winner is not None:
            continue
        seat = game.current
        for _ in range(per_game):
            g = game.clone(copy_rng=True)
            p = g.players[seat]
            need = rng.choice((7, 8, 9)) - p.points
            if need > 0:
                _vp_cards(g, seat, need)
            for r in Resource:
                p.resources[r] = rng.randrange(0, 4)
            out.append((g, seat))
    return out


def test_closer_finds_every_finish_win_and_its_plans_replay_legally():
    from catan_ai.finish import winning_plan
    states = _boosted_states(range(40, 70))
    found = finish_found = 0
    for game, seat in states:
        view = _obs(game, seat)
        plan, nodes, status = cd.closer_plan(view, seat)
        assert nodes <= cd.NODE_CAP
        ref = winning_plan(view, seat, depth=cd.DEPTH, node_cap=cd.NODE_CAP)
        if ref:
            finish_found += 1
            assert plan, 'the closer missed a win finish.winning_plan found'
        if not plan:
            continue
        found += 1
        _assert_replays(game, seat, plan)
    assert finish_found >= 3 and found >= finish_found


def _assert_replays(game, seat, plan):
    """Every step of ``plan`` is legal at its turn on the real game (real bank, hands, robber) and the last wins."""
    real = game.clone(copy_rng=True)
    for i, action in enumerate(plan):
        assert real.winner is None and action in real.legal_actions(seat), (i, action, real.phase)
        real.apply(seat, action)
    assert real.winner == seat
    knights = [i for i, a in enumerate(plan) if a.get('card') == 'knight']
    assert knights in ([], [len(plan) - 1])   # a knight only as the winning move
    assert not any(a['type'] in ('move_robber', 'steal') for a in plan)


def _codex_repro():
    """Codex HOLD @98b68b7: a non-winning knight line through the projection's robber (tile 0, empty hands)."""
    game, seat = _settled_state(11)
    occupied = game.occupied()
    v = next(v for v in range(54) if v not in occupied and not any(n in occupied for n in game.board.neighbors[v]))
    game.players[seat].settlements.add(v)   # 9 true VP
    game.turn = max(game.turn, 1)
    game.players[seat].development.append(('knight', 0))
    _hand(game, seat, grain=2, ore=2, wool=4)
    game.robber_tile = 1
    return game, seat


def test_codex_repro_no_knight_robber_continuation():
    game, seat = _codex_repro()
    view = _obs(game, seat)
    for cap in (3, cd.NODE_CAP):
        plan, nodes, status = cd.closer_plan(view, seat, node_cap=cap)
        assert nodes <= cap
        assert not any(a.get('card') == 'knight' for a in plan)
        if plan:
            _assert_replays(game, seat, plan)
    plan, _, status = cd.closer_plan(view, seat)
    assert status == 'win' and plan[-1]['type'] == 'build_city'


def test_closer_engine_applications_never_exceed_the_cap(monkeypatch):
    calls = []
    real_apply = cd._apply
    monkeypatch.setattr(cd, '_apply', lambda g, s, a: calls.append(a) or real_apply(g, s, a))
    states = [_codex_repro()] + _boosted_states(range(70, 80), per_game=3)
    for game, seat in states:
        view = _obs(game, seat)
        for cap in (1, 3, 17, cd.NODE_CAP):
            calls.clear()
            plan, nodes, status = cd.closer_plan(view, seat, node_cap=cap)
            assert len(calls) == nodes <= cap
            if status == 'cap':
                assert plan == [] and nodes == cap


# ------------------------------------------------------------------------------------------------ mixin
class _Stub:
    """Just enough of the fast planner for the mixin: a scripted served move and TO offers."""

    def __init__(self, served=None, offers=()):
        self.served, self.offers, self.calls = served, list(offers), 0
        self.net = SimpleNamespace()
        self._dev_plan = ('x',)

    def admission_identity(self):
        return {'base': 1}

    def ranked_offers(self, view, seat):
        return list(self.offers)

    def choose(self, view, seat):
        self.calls += 1
        return dict(self.served(view, seat) if callable(self.served) else self.served)


def _mixed(arm, **kw):
    cls = type('M', (cd.CloserDCMixin, _Stub), {'CD_FLAGS': frozenset(cd.ARMS[arm])})
    bot = cls(**kw)
    bot._cd_state()
    return bot


def test_flags_off_passes_every_decision_through():
    game, seat = _closer_state()
    _vp_cards(game, seat, 5)
    _hand(game, seat, grain=2, ore=3)
    bot = _mixed('off', served={'type': 'end_turn'}, offers=[(0.1, {'type': 'offer_trade', 'recipient': 1})])
    view = _obs(game, seat)
    assert bot.choose(view, seat) == {'type': 'end_turn'} and bot.calls == 1
    assert bot.ranked_offers(view, seat) == bot.offers and bot.offer_partners({'type': 'offer_trade'}) is None
    assert bot.admission_identity() == {'base': 1, 'closer_dc': 'off'}
    assert _mixed('C').admission_identity()['closer_dc'] == f'{cd.IDENTITY}: closer+denial+belief+stop8+dc'


def test_closer_plays_before_the_served_move():
    game, seat = _settled_state()
    _vp_cards(game, seat, 1)
    _hand(game, seat, grain=2, ore=2, wool=4)
    view = _obs(game, seat)
    offer = {'type': 'offer_trade', 'recipient': (seat + 1) % 4, 'give': {'wool': 1}, 'receive': {'ore': 1}}
    bot = _mixed('A', served=offer)   # the offer-first gate would offer
    action = bot.choose(view, seat)
    assert action['type'] == 'bank_trade' and bot.calls == 0 and bot._dev_plan is None
    assert bot.cd_stats['closer_acts'] == 1
    game.apply(seat, action)
    assert bot.choose(_obs(game, seat), seat)['type'] == 'build_city' and bot.calls == 0
    assert _mixed('B', served=offer).choose(view, seat) == offer   # arm B has no closer


def test_closer_falls_through_when_not_winnable():
    game, seat = _settled_state()
    _hand(game, seat, grain=1)
    bot = _mixed('A', served={'type': 'end_turn'})
    assert bot.choose(_obs(game, seat), seat) == {'type': 'end_turn'} and bot.calls == 1
    assert bot.cd_stats['closer_bound'] == 1 and bot.cd_stats['closer_acts'] == 0


def _trade_view(owner_points, owner_cards=0, seat=0, owner=1):
    accept, reject = {'type': 'accept_trade'}, {'type': 'reject_trade'}
    players = [SimpleNamespace(public_points=owner_points if s == owner else 3, development_count=owner_cards if s == owner else 0,
                               development=() if s == seat else None, knights=0, resource_count=3) for s in range(4)]
    return SimpleNamespace(phase='trade_response', seat=seat, trade_offer={'owner': owner}, actions=(accept, reject),
                           players=players, events=(), discard_remaining={}), accept, reject


@pytest.mark.parametrize('points,cards,p,denied', [(8, 0, 0.0, True), (7, 2, 0.75, True), (7, 2, 0.6, False),
                                                    (6, 3, 0.99, False)])
def test_denial_rejects_threat_proposals_only(monkeypatch, points, cards, p, denied):
    monkeypatch.setattr(cd, 'p_holds_vp', lambda v, s: p)
    view, accept, reject = _trade_view(points, cards)
    for arm, on in (('A', denied), ('B', False)):
        bot = _mixed(arm, served=accept)
        assert bot.choose(view, 0) == (reject if on else accept) and bot.calls == 1


def test_denial_offers_and_partners_skip_threats(monkeypatch):
    game, seat = _actions_state()
    view = _obs(game, seat)
    leader = (seat + 1) % 4
    monkeypatch.setattr(cd, 'threats', lambda v, s: frozenset({leader}))
    monkeypatch.setattr(cd, 'ranked_excluding', lambda planner, v, s, excluded: [('ranked', sorted(excluded))])
    offer = {'type': 'offer_trade', 'recipient': (seat + 2) % 4, 'give': {'wool': 1}, 'receive': {'ore': 1}}
    bot = _mixed('A', served=offer, offers=[(0.2, offer)])
    assert bot.ranked_offers(view, seat) == [('ranked', [leader])]
    assert bot.choose(view, seat) == offer
    assert bot.offer_partners(offer) == [s for s in range(4) if s not in (seat, leader)]
    assert bot.offer_partners({'type': 'end_turn'}) is None
    monkeypatch.setattr(cd, 'threats', lambda v, s: frozenset())
    bot.choose(view, seat)
    assert bot.offer_partners(offer) is None and bot.ranked_offers(view, seat) == [(0.2, offer)]


def test_stop8_suppresses_our_offers_at_eight_public():
    game, seat = _actions_state()
    offer = {'type': 'offer_trade', 'recipient': (seat + 1) % 4, 'give': {'wool': 1}, 'receive': {'ore': 1}}
    for vp_cities, suppressed in ((3, True), (2, False)):
        g = game.clone(copy_rng=True)
        p = g.players[seat]
        p.cities = set(p.settlements)
        p.settlements = set()
        if vp_cities == 3:
            p.longest_road_award = True
            g.longest_road_holder = seat
            p.largest_army = True
            g.largest_army_holder = seat   # 4 + 2 + 2 = 8 public
        view = _obs(g, seat)
        bot = _mixed('A', offers=[(0.2, offer)])
        bot._cd_threats = frozenset()
        out = bot.ranked_offers(view, seat)
        assert (out == []) is suppressed
        assert bot.cd_stats['stop8_suppressed'] == int(suppressed)
        assert _mixed('B', offers=[(0.2, offer)]).ranked_offers(view, seat) == [(0.2, offer)]


def test_arms_and_factories():
    assert set(cd.FACTORIES.values()) == {'A', 'B', 'C', *cd.NET_ARMS} and all(cd.ARMS[a] == cd.ARMS['C'] for a in cd.NET_ARMS)
    assert set(cd.ARMS['C']) == set(cd.ARMS['A']) | set(cd.ARMS['B']) and 'stop8' in cd.ARMS['A']
    with pytest.raises(ValueError):
        cd.flags_class(_Stub, 'D')
    pytest.importorskip('torch')
    with pytest.raises(TypeError):
        cd.flags_class(_Stub, 'A')


def test_arena_routes_the_closer_seats(monkeypatch):
    from scripts import openhex_arena as oa, value_swap_seat as seat
    for stem in ('checkpoints/value-c03n', 'checkpoints/value-c03v'):   # candidates: routed once their nets are pinned
        monkeypatch.setitem(seat.PINS_V3, stem, seat.PINS_V3.get(stem, ('c03', 'n', 'm', 'p')))
    for factory, arm in cd.FACTORIES.items():
        stem = cd.SEAT_STEMS[arm][-1]
        spec = f'plugin:scripts.r20_closer_dc:{factory}:{stem}'
        assert oa._fast_v3(spec) and oa._closer_arm(spec) == arm and oa._trade_rules(spec) is None
        assert oa._swap_seat(spec)[0] == stem
        seen = []
        monkeypatch.setattr(cd, 'traces', lambda *a, seen=seen: seen.append(a) or ['t'])
        assert oa._traces(spec, 5, 1, 'float64') == ['t'] and seen == [(stem, 5, 1, 'float64', arm)]
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat(f'plugin:scripts.r20_closer_dc:make_r20_x_seat:{STEM}')
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat('plugin:scripts.r20_closer_dc:make_r20_dc_seat:checkpoints/value-t15c')
    assert oa._closer_arm(f'{oa.FAST_V3_MODULE}{oa.FAST_V3_FACTORY}:{STEM}') is None


def test_only_arm_c_may_serve_the_challenger_net(monkeypatch):
    """``SEAT_STEMS``: value-c02v on Release 21's seat (arm C) only, and only once it is pinned; no other pinned net."""
    from scripts import openhex_arena as oa
    from scripts import value_swap_seat as seat
    c02v = 'checkpoints/value-c02v'
    assert cd.SEAT_STEMS == {'A': (STEM,), 'B': (STEM,), 'C': (STEM, c02v), cd.TWO_NETS: (c02v,),
                             'C03_ONE': ('checkpoints/value-c03n',), 'C03_PAIR': ('checkpoints/value-c03v',)}
    assert all(s in ({**seat.PINS_V3, c02v: None}) for k in ('A', 'B', 'C', cd.TWO_NETS) for s in cd.SEAT_STEMS[k])
    spec = f'plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:{c02v}'
    unpinned = {k: v for k, v in seat.PINS_V3.items() if k != c02v}
    monkeypatch.setattr(seat, 'PINS_V3', unpinned)
    with pytest.raises(oa.AdmissionRefused, match='unknown fast v3 seat'):
        oa._swap_seat(spec)
    monkeypatch.setattr(seat, 'PINS_V3', {**unpinned, c02v: ('c02v', 'n', 'm', 'p')})
    assert oa._swap_seat(spec) == (c02v, seat.FACTORY_BASES['make_r16_vp_to_v3_seat'])
    for factory in ('make_r20_closer_seat', 'make_r20_dc_seat'):
        with pytest.raises(oa.AdmissionRefused, match='serves'):
            oa._swap_seat(f'plugin:scripts.r20_closer_dc:{factory}:{c02v}')
    with pytest.raises(oa.AdmissionRefused, match='serves'):
        oa._swap_seat('plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:checkpoints/value-c01vms')
    for factory, stem in ((cd.make_r20_closer_seat, c02v), (cd.make_r20_closer_dc_seat, 'checkpoints/value-c01vms')):
        with pytest.raises(ValueError, match='serves'):
            factory(client=None, color='red', seed=0, arg=stem)


# ------------------------------------------------------------------------------------------------ native (weights)
def _native_ready():
    return os.environ.get('CATAN_ENGINE') == 'cython' and (ROOT / f'{STEM}.npz').exists()


@pytest.mark.skipif(not _native_ready(), reason='needs Cython and the local value-c01vm export')
def test_flags_off_replays_the_stock_fast_seat_and_arm_c_stays_legal():
    from scripts.value_swap_seat import PINS_V3
    from scripts.vpto_perf_v3 import traces
    seed = 23899990
    assert cd.traces(STEM, seed, 1, 'float64', 'off') == traces(STEM, seed, 1, 'float64')
    digest, bots = cd.play(STEM, seed, 'float64', 'C')   # Game.apply raises on any illegal move or offer
    assert all(b.net.inner.meta['npz_sha256'] == PINS_V3[STEM][1] for b in bots)   # dc and belief score on c01vm
    stats = [b.cd_stats for b in bots]
    assert all(s['stop8_guard'] == 0 and s['denial_guard'] == 0 for s in stats)
    assert sum(s['closer_checks'] for s in stats) > 0
