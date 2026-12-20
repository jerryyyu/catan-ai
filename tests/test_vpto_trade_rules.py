"""Trade/expansion rules A, B, C on Release 19's fast seat (scripts/vpto_trade_rules.py).

* each rule fires exactly in its defined situation (constructed engine states; the mixin on a stub planner);
* the rules read only our own hand and public state (``Observation``: other hands are None; outputs are unchanged
  when an opponent's hidden hand changes);
* offers and answers stay engine moves (offers through ``Game.apply``; B plays only a legal ranked move);
* arena routing of the three seat specs; with native weights and Cython: rules off replays the stock fast seat byte
  for byte, and an ABC self-play game runs every move through the engine."""
import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts import vpto_trade_rules as tr  # noqa: E402

STEM = 'checkpoints/value-t16v3'


def _actions_state(seed=11):
    """A seeded game after setup (first legal move each step), in the first player's action phase after a roll."""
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


def _obs(game, seat):
    return Observation.from_game(game, seat, include_events=False)


# ------------------------------------------------------------------------------------------------ definitions
def test_gives_reserve():
    assert tr.gives_reserve({'brick': 1}) and tr.gives_reserve({Resource.LUMBER: 2, 'ore': 1})
    assert not tr.gives_reserve({'ore': 1, 'wool': 2}) and not tr.gives_reserve({'brick': 0}) and not tr.gives_reserve(None)


def test_spot_distances_and_live_follow_the_public_board():
    from catan_ai.openhex_tuned import open_spots, road_distances
    game, seat = _actions_state()
    view = _obs(game, seat)
    dist = tr.spot_distances(view, seat)
    raw = road_distances(view, seat)
    touched = {v for e in view.players[seat].roads for v in e}
    assert set(dist) <= set(open_spots(view))
    assert all(raw[v] == d and (d > 0 or v in touched) for v, d in dist.items())
    assert tr.expansion_live(view, seat) == (len(view.players[seat].settlements) < 5
                                            and any(d <= 2 for d in dist.values()))
    assert tr.expansion_live(view, seat)   # two settlements after setup, open spots one or two roads out


@pytest.mark.parametrize('dists,settlements,live', [
    ({}, 2, False), ({7: 3}, 2, False), ({7: 3, 9: 2}, 2, True), ({7: 1}, 2, True), ({7: 0}, 4, True),
    ({7: 0}, 5, False)])
def test_expansion_live_boundaries(monkeypatch, dists, settlements, live):
    from types import SimpleNamespace
    view = SimpleNamespace(players=[SimpleNamespace(settlements=frozenset(range(settlements)))])
    monkeypatch.setattr(tr, 'spot_distances', lambda v, s: dists)
    assert tr.expansion_live(view, 0) is live


def test_road_to_spot_fires_only_in_its_situation():
    game, seat = _actions_state()
    _hand(game, seat, brick=1, lumber=1, ore=2)
    view = _obs(game, seat)
    one = {v for v, d in tr.spot_distances(view, seat).items() if d == 1}
    assert one, 'the constructed state needs a spot one road away'
    road = tr.road_to_spot(view, seat)
    assert road is not None and road in view.legal_actions(seat) and set(road['edge']) & one
    # ... never when a settlement is affordable, without a road's cost, or at five settlements
    _hand(game, seat, brick=1, lumber=1, wool=1, grain=1)
    assert tr.road_to_spot(_obs(game, seat), seat) is None
    _hand(game, seat, brick=1, ore=3)
    assert tr.road_to_spot(_obs(game, seat), seat) is None
    _hand(game, seat, brick=1, lumber=1, ore=2)
    from dataclasses import replace
    five = replace(view.players[seat], settlements=frozenset([*view.players[seat].settlements, 90, 91, 92]))
    assert len(five.settlements) >= 5
    players = list(view.players)
    players[seat] = five
    assert tr.road_to_spot(replace(view, players=tuple(players)), seat) is None


def test_road_to_spot_needs_a_spot_exactly_one_road_away(monkeypatch):
    game, seat = _actions_state()
    _hand(game, seat, brick=1, lumber=1)
    view = _obs(game, seat)
    real = tr.spot_distances(view, seat)
    assert tr.road_to_spot(view, seat) is not None
    for d in (0, 2, 3):   # the same spots at any other distance: no road
        monkeypatch.setattr(tr, 'spot_distances', lambda v, s, d=d: {k: d for k in real})
        assert tr.road_to_spot(view, seat) is None


def test_rules_read_only_public_state_and_our_hand():
    """Changing an opponent's hidden hand changes none of the rule inputs or outputs; the views carry no other hand."""
    game, seat = _actions_state()
    _hand(game, seat, brick=1, lumber=1, ore=1)
    before = _obs(game, seat)
    assert all(p.resources is None for i, p in enumerate(before.players) if i != seat)
    out = (tr.spot_distances(before, seat), tr.expansion_live(before, seat), tr.road_to_spot(before, seat))
    other = (seat + 1) % 4
    _hand(game, other, brick=5, lumber=5, wool=5, grain=5, ore=5)
    after = _obs(game, seat)
    assert (tr.spot_distances(after, seat), tr.expansion_live(after, seat), tr.road_to_spot(after, seat)) == out


# ------------------------------------------------------------------------------------------------ the mixin
class _Stub:
    """Just enough of the fast planner for the mixin: scripted served move, ranked pick and TO offers."""
    T = True

    def __init__(self, served=None, pick=None, offers=()):
        self.served, self.pick, self.offers = served, pick, list(offers)
        self.last_offer_turn, self._oh_turn, self._oh_made = -1, None, []
        self.picks = 0
        self._dev_plan = None

    def admission_identity(self):
        return {'base': 1}

    def ranked_offers(self, view, seat):
        return list(self.offers)

    def _end_of_turn_offer(self, view, seat, action):   # openhex_tuned's T step, verbatim in shape
        import json
        if view.phase != 'actions' or action.get('type') != 'end_turn':
            return action
        if self._oh_turn != view.turn:
            self._oh_turn, self._oh_made = view.turn, []
        if len(self._oh_made) >= 3:
            return action
        for _gain, offer in self.ranked_offers(view, seat):
            key = json.dumps([offer['give'], offer['receive']], sort_keys=True)
            if key in self._oh_made:
                continue
            self._oh_made.append(key)
            return offer
        return action

    def choose(self, view, seat):
        if callable(self.served):
            return self.served(self, view, seat)
        return self.served

    def _pick(self, view, seat, fixed=True):
        self.picks += 1
        return self.pick


def _mixed(rules, **kw):
    cls = type('T', (tr.TradeRulesMixin, _Stub), {'TR_RULES': rules})
    bot = cls(**kw)
    bot._tr_state()
    return bot


def _offer(give, get='ore', rec=1):
    return {'type': 'offer_trade', 'recipient': rec, 'give': give, 'receive': {get: 1}}


def _eot(bot, view, seat):
    return bot._end_of_turn_offer(view, seat, {'type': 'end_turn'})


def test_rule_a_filters_reserve_offers_only_while_live(monkeypatch):
    game, seat = _actions_state()
    view = _obs(game, seat)
    wb, ok = _offer({'lumber': 1}), _offer({'wool': 1})
    for live, want in ((True, ok), (False, wb)):
        monkeypatch.setattr(tr, 'expansion_live', lambda v, s, live=live: live)
        bot = _mixed('A', served=_eot, offers=[(0.3, wb), (0.2, ok)])
        assert bot.choose(view, seat) == want
        assert bot.tr_stats['a_offer_changed'] == live and bot.tr_stats['a_offers_dropped'] == live
    # only reserve offers on the list and live: the turn ends
    monkeypatch.setattr(tr, 'expansion_live', lambda v, s: True)
    bot = _mixed('A', served=_eot, offers=[(0.3, wb), (0.2, _offer({'brick': 1, 'wool': 1}))])
    assert bot.choose(view, seat) == {'type': 'end_turn'} and bot._oh_made == []
    # rules off: the stub's own step, untouched
    bot = _mixed('', served=_eot, offers=[(0.3, wb)])
    assert bot.choose(view, seat) == wb and bot.tr_stats['actions'] == 0


def _answer_state(give, receive):
    """A trade_response view: another seat offers us ``give`` for our ``receive`` (engine legality)."""
    game, owner = _actions_state()
    me = (owner + 1) % 4
    _hand(game, owner, **{k: 2 for k in ('brick', 'lumber', 'wool', 'grain', 'ore')})
    _hand(game, me, **{k: 2 for k in ('brick', 'lumber', 'wool', 'grain', 'ore')})
    game.apply(owner, {'type': 'offer_trade', 'recipient': me, 'give': give, 'receive': receive})
    assert game.phase == 'trade_response' and game.current == me
    return game, me


def test_rule_a_rejects_answers_that_give_reserve_while_live(monkeypatch):
    for receive, live, rejects in (({'brick': 1}, True, True), ({'lumber': 1}, True, True),
                                   ({'brick': 1}, False, False), ({'ore': 1}, True, False)):
        game, me = _answer_state({'grain': 1}, receive)
        view = _obs(game, me)
        accept = next(a for a in view.actions if a['type'] == 'accept_trade')
        reject = next(a for a in view.actions if a['type'] == 'reject_trade')
        monkeypatch.setattr(tr, 'expansion_live', lambda v, s, live=live: live)
        bot = _mixed('A', served=accept)
        got = bot.choose(view, me)
        assert got == (reject if rejects else accept) and bot.tr_stats['a_reject'] == rejects
        assert got in view.legal_actions(me)
        assert _mixed('A', served=reject).choose(view, me) == reject   # a decline is never turned into an accept
        assert _mixed('BC', served=accept).choose(view, me) == accept   # only A touches answers


def test_rule_b_plays_the_ranked_move_and_withdraws_the_offer():
    game, seat = _actions_state()
    _hand(game, seat, brick=1, lumber=1, ore=1)
    view = _obs(game, seat)
    road = next(a for a in view.legal_actions(seat) if a['type'] == 'build_road')
    offer = _offer({'ore': 1}, get='wool')
    # the ranked pick acts: its first legal move replaces the offer, and the turn's offer bookkeeping is restored
    bot = _mixed('B', served=_eot, offers=[(0.3, offer)], pick=[road])
    assert bot.choose(view, seat) == road and bot._oh_made == [] and bot._oh_turn is None
    assert bot.tr_stats['b_checked'] == bot.tr_stats['b_replaced'] == 1
    # the ranked pick ends the turn (or is unavailable): the offer stands
    for pick in ([], None):
        bot = _mixed('B', served=_eot, offers=[(0.3, offer)], pick=pick)
        assert bot.choose(view, seat) == offer and len(bot._oh_made) == 1 and bot.tr_stats['b_replaced'] == 0
    # an illegal first move is never played
    bot = _mixed('B', served=_eot, offers=[(0.3, offer)], pick=[{'type': 'build_city', 'vertex': -1}])
    assert bot.choose(view, seat) == offer
    # non-offer moves never consult the ranked planner
    bot = _mixed('B', served=road, pick=[{'type': 'end_turn'}])
    assert bot.choose(view, seat) == road and bot.picks == 0
    # without B the offer stands
    bot = _mixed('A', served=_eot, offers=[(0.3, offer)], pick=[road])
    assert bot.choose(view, seat) == offer and bot.picks == 0


def test_rule_c_turns_a_turn_end_into_the_road(monkeypatch):
    game, seat = _actions_state()
    _hand(game, seat, brick=1, lumber=1, ore=2)
    view = _obs(game, seat)
    want = tr.road_to_spot(view, seat)
    assert want is not None
    offer = _offer({'ore': 1}, get='wool')
    for served in ({'type': 'end_turn'}, _eot):
        bot = _mixed('C', served=served, offers=[(0.3, offer)])
        assert bot.choose(view, seat) == want and bot.tr_stats['c_road'] == 1 and bot._oh_made == []
    city = {'type': 'buy_development'}
    assert _mixed('C', served=city).choose(view, seat) == city   # only a turn end is replaced
    monkeypatch.setattr(tr, 'road_to_spot', lambda v, s: None)
    assert _mixed('C', served={'type': 'end_turn'}).choose(view, seat) == {'type': 'end_turn'}


def test_identity_and_rule_sets():
    assert _mixed('', served=None).admission_identity() == {'base': 1, 'trade_rules': 'off'}
    assert _mixed('AB', served=None).admission_identity()['trade_rules'] == f'{tr.IDENTITY}: A+B'
    assert set(tr.FACTORIES.values()) == {'A', 'AB', 'ABC'}
    for bad in ('BA', 'AA', 'D'):
        with pytest.raises(ValueError):
            tr.rules_class(_Stub, bad)
    pytest.importorskip('torch')
    with pytest.raises(TypeError):
        tr.rules_class(_Stub, 'A')


def test_arena_routes_the_trade_seats(monkeypatch):
    from scripts import openhex_arena as oa
    for factory, rules in tr.FACTORIES.items():
        spec = f'plugin:scripts.vpto_trade_rules:{factory}:{STEM}'
        assert oa._fast_v3(spec) and oa._trade_rules(spec) == rules and not oa._head_v3(spec)
        assert oa._swap_seat(spec)[0] == STEM
        seen = []
        monkeypatch.setattr(tr, 'traces', lambda *a, seen=seen: seen.append(a) or ['t'])
        assert oa._traces(spec, 5, 1, 'float64') == ['t'] and seen == [(STEM, 5, 1, 'float64', rules)]
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat(f'plugin:scripts.vpto_trade_rules:make_r16_vp_to_v3_trade_b_seat:{STEM}')
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat('plugin:scripts.vpto_trade_rules:make_r16_vp_to_v3_trade_a_seat:checkpoints/value-t15c')
    assert oa._trade_rules(f'{oa.FAST_V3_MODULE}{oa.FAST_V3_FACTORY}:{STEM}') is None


# ------------------------------------------------------------------------------------------------ native (weights)
def _native_ready():
    return os.environ.get('CATAN_ENGINE') == 'cython' and (ROOT / f'{STEM}.npz').exists()


@pytest.mark.skipif(not _native_ready(), reason='needs Cython and the local value-t16v3 export')
def test_rules_off_replays_the_stock_fast_seat_and_abc_stays_legal():
    from scripts.vpto_perf_v3 import traces
    seed = 23899990
    assert tr.traces(STEM, seed, 1, 'float64', '') == traces(STEM, seed, 1, 'float64')
    digest, bots = tr.play(STEM, seed, 'float64', 'ABC')   # Game.apply raises on any illegal move or offer
    stats = [b.tr_stats for b in bots]
    assert all(s['a_guard'] == 0 for s in stats)
    assert sum(s['a_offer_changed'] for s in stats) > 0 and sum(s['b_checked'] for s in stats) > 0
