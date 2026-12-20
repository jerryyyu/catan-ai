"""Release 19's fast v3 seat with opt-in trade/expansion rules A, B, C (GS-table DEV screen trade-rules-gs-dev).

From the 2026-12-19 expansion diagnosis: R19's player trades net it -1.28 lumber and -0.83 brick per game at the
GoodSettler table (GS nets +0.43 / +0.28), mostly through the end-of-turn TO offers, which the served-first gate
(``purchase_scoring.PVSearchTilesBuyFixPlanner.choose``) returns before the ranked planner sees the builds.

``TradeRulesMixin`` is composed in front of the fast planner class (``vpto_perf_v3.make_fast_planner``), so every
rule sees the final move of the stock seat and only edits it. ``rules`` is a subset of ``'ABC'``; the empty set is
the stock seat move for move (only ``admission_identity`` gains ``trade_rules: off``).

Definitions (all read our own hand and public state only, ``Observation`` fields: our ``resources``, every seat's
pieces, the board; never the card-counted world or another seat's hand):

* expansion live (``expansion_live``): we have < 5 settlements on the board and some open spot
  (``openhex_tuned.open_spots``: empty, distance rule) is reachable: ``openhex_tuned.road_distances`` 1 or 2, or 0
  with one of our roads touching it (a spot we could settle now). The diagnosis' definition exactly.
* A, keep wood and brick while expanding: while expansion is live, (i) no offer we make gives lumber or brick (the
  TO ranked offers are filtered, so the end-of-turn step sends the best remaining offer or ends the turn); (ii) we
  reject any player trade (an offer or a counter) that asks us to give lumber or brick.
* B, rank before offering: when the stock seat's move is an ``offer_trade`` (served-first gate or the PV end path),
  ask the ranked planner (``_pick``, memoized per decision) for its pick; if the pick is not end-turn (non-empty) and
  its first move is legal, play that move instead and withdraw the offer (the offer bookkeeping of the turn is
  restored, as if it had not been made). If the pick is end-turn the offer stands.
* C, road toward a spot one road away: when the move would end the turn (``end_turn`` or an ``offer_trade``), we have
  < 5 settlements, a road is affordable (hand >= 1 brick and 1 lumber) but a settlement is not, and some open spot
  is exactly one road away (``road_distances`` 1), build the legal road that touches the best such spot (spot value
  ``openhex_tuned.spot_values``: pips + 1 per resource type we do not yet produce; ties by vertex, then edge).

Arms are cumulative in the screen (A, AB, ABC); the rules apply in the order A (inside the stock move), B, C.

    plugin:scripts.vpto_trade_rules:make_r16_vp_to_v3_trade_a_seat:checkpoints/value-t16v3
    plugin:scripts.vpto_trade_rules:make_r16_vp_to_v3_trade_ab_seat:checkpoints/value-t16v3
    plugin:scripts.vpto_trade_rules:make_r16_vp_to_v3_trade_abc_seat:checkpoints/value-t16v3
"""
from __future__ import annotations

from functools import lru_cache

RESERVE = ('lumber', 'brick')   # A: the road/settlement cards we keep while expanding
MAX_SETTLEMENTS = 5             # settlement pieces; at 5 on the board no rule fires
REACH = 2                       # expansion live: an open spot within this many roads
RULES = ('A', 'B', 'C')
FACTORIES = {'make_r16_vp_to_v3_trade_a_seat': 'A', 'make_r16_vp_to_v3_trade_ab_seat': 'AB',
             'make_r16_vp_to_v3_trade_abc_seat': 'ABC'}
IDENTITY = 'trade-rules-v1'


def _key(r) -> str:
    return getattr(r, 'value', r)


def gives_reserve(bundle) -> bool:
    """Does a trade side (resource -> count) contain lumber or brick?"""
    return any(_key(r) in RESERVE and n > 0 for r, n in (bundle or {}).items())


def _own_touched(me) -> set:
    return {v for e in me.roads for v in e}


def spot_distances(view, seat) -> dict:
    """{open spot: roads we still need to settle it}, only spots within ``openhex_tuned.MAX_DISTANCE`` roads; a
    distance-0 spot counts only when one of our roads touches it."""
    from catan_ai.openhex_tuned import open_spots, road_distances
    me = view.players[seat]
    dist = road_distances(view, seat)
    touched = _own_touched(me)
    out = {}
    for v in open_spots(view):
        d = dist.get(v)
        if d is None or (d == 0 and v not in touched):
            continue
        out[v] = d
    return out


def expansion_live(view, seat) -> bool:
    """< 5 settlements and an open spot at most ``REACH`` roads away (public pieces only)."""
    if len(view.players[seat].settlements) >= MAX_SETTLEMENTS:
        return False
    return any(d <= REACH for d in spot_distances(view, seat).values())


def _hand(view, seat) -> dict:
    return {_key(r): int(n) for r, n in (view.players[seat].resources or {}).items()}


def road_to_spot(view, seat):
    """Rule C's road, or None: < 5 settlements, road affordable, settlement not, and a legal road that touches an open
    spot exactly one road away (the best spot by ``spot_values``, then the lowest vertex and edge)."""
    from catan_ai.engine import Resource
    from catan_ai.openhex_tuned import spot_values
    me = view.players[seat]
    if len(me.settlements) >= MAX_SETTLEMENTS:
        return None
    hand = _hand(view, seat)
    if hand.get('brick', 0) < 1 or hand.get('lumber', 0) < 1:
        return None
    if all(hand.get(r, 0) >= 1 for r in ('brick', 'lumber', 'wool', 'grain')):
        return None
    one = {v for v, d in spot_distances(view, seat).items() if d == 1}
    if not one:
        return None
    roads = [a for a in view.legal_actions(seat) if a['type'] == 'build_road']
    if not roads:
        return None
    produced = set()
    for t in view.board.tiles:
        if isinstance(t.resource, Resource) and any(v in me.settlements or v in me.cities for v in t.vertices):
            produced.add(t.resource)
    values = spot_values(view.board, produced)
    best = None
    for a in roads:
        for v in a['edge']:
            if v in one:
                key = (-values.get(v, 0.0), v, tuple(a['edge']))
                if best is None or key < best[0]:
                    best = (key, a)
    return None if best is None else dict(best[1])


class TradeRulesMixin:
    """In front of the fast v3 planner class; ``TR_RULES`` '' is the fast seat move for move."""

    TR_RULES = ''

    def _tr_state(self):
        if not hasattr(self, 'tr_stats'):
            self.tr_stats = {'actions': 0, 'answers': 0, 'live_actions': 0, 'a_offer_changed': 0, 'a_offers_dropped': 0,
                             'a_reject': 0, 'a_guard': 0, 'b_checked': 0, 'b_replaced': 0, 'c_road': 0}
            self._tr_unfiltered = None
        return self.tr_stats

    def admission_identity(self):
        rules = '+'.join(self.TR_RULES) or 'off'
        return {**super().admission_identity(), 'trade_rules': f'{IDENTITY}: {rules}' if self.TR_RULES else 'off'}

    # ------------------------------------------------------------------------------------------------ A: offers
    def ranked_offers(self, view, seat):
        offers = super().ranked_offers(view, seat)
        if 'A' not in self.TR_RULES:
            return offers
        self._tr_state()
        self._tr_unfiltered = list(offers)
        if not offers or not expansion_live(view, seat):
            return offers
        kept = [(g, o) for g, o in offers if not gives_reserve(o['give'])]
        self.tr_stats['a_offers_dropped'] += len(offers) - len(kept)
        return kept

    def _end_of_turn_offer(self, view, seat, action):
        if 'A' not in self.TR_RULES or not getattr(self, 'T', False):
            return super()._end_of_turn_offer(view, seat, action)
        import json
        from catan_ai.openhex_tuned import OFFERS_PER_TURN
        self._tr_state()
        made = list(self._oh_made) if self._oh_turn == view.turn else []
        self._tr_unfiltered = None
        out = super()._end_of_turn_offer(view, seat, action)
        unfiltered = self._tr_unfiltered
        self._tr_unfiltered = None
        if unfiltered is not None and len(made) < OFFERS_PER_TURN:   # what the stock step would have sent
            stock = next((o for _g, o in unfiltered
                          if json.dumps([o['give'], o['receive']], sort_keys=True) not in made), action)
            self.tr_stats['a_offer_changed'] += stock != out
        return out

    # ------------------------------------------------------------------------------------------------ choice
    def _tr_snapshot(self):
        return self.last_offer_turn, getattr(self, '_oh_turn', None), list(getattr(self, '_oh_made', []))

    def _tr_restore(self, snap):
        self.last_offer_turn, self._oh_turn, self._oh_made = snap[0], snap[1], list(snap[2])

    def choose(self, view, seat):
        rules = self.TR_RULES
        if not rules or view.phase not in ('actions', 'trade_response'):
            return super().choose(view, seat)
        stats = self._tr_state()
        if view.phase == 'trade_response':
            served = super().choose(view, seat)
            if 'A' not in rules or view.trade_offer is None:
                return served
            from scripts.trade_answers_r15 import answer_options
            options = answer_options(view)
            if options is None:
                return served
            stats['answers'] += 1
            accept, reject = options
            if served == accept and gives_reserve(view.trade_offer.get('receive')) and expansion_live(view, seat):
                stats['a_reject'] += 1
                return dict(reject)
            return served
        snap = self._tr_snapshot()
        action = super().choose(view, seat)
        stats['actions'] += 1
        live = expansion_live(view, seat)
        stats['live_actions'] += live
        if 'A' in rules and live and action.get('type') == 'offer_trade' and gives_reserve(action.get('give')):
            stats['a_guard'] += 1   # never expected: every offer path goes through ranked_offers
            self._tr_restore(snap)
            action = {'type': 'end_turn'}
        if 'B' in rules and action.get('type') == 'offer_trade':
            stats['b_checked'] += 1
            pick = self._pick(view, seat)
            if pick and pick[0] in view.legal_actions(seat):
                from catan_ai.devcard_planner import FOLLOWED
                stats['b_replaced'] += 1
                self._tr_restore(snap)
                action = dict(pick[0])
                if action.get('type') == 'play_development' and action.get('card') in FOLLOWED and len(pick) > 1:
                    self._dev_plan = (view.turn, seat, [dict(a) for a in pick[1:]])   # as DevCardMixin.choose
        if 'C' in rules and action.get('type') in ('end_turn', 'offer_trade'):
            road = road_to_spot(view, seat)
            if road is not None:
                stats['c_road'] += 1
                if action.get('type') == 'offer_trade':
                    self._tr_restore(snap)
                action = road
        return action


@lru_cache(maxsize=16)
def rules_class(base, rules: str):
    if any(r not in RULES for r in rules) or list(rules) != sorted(set(rules)):
        raise ValueError(f'trade rules must be an ordered subset of {"".join(RULES)!r}, not {rules!r}')
    from scripts.vpto_perf_picker import LazyPicker
    if not issubclass(base, LazyPicker):
        raise TypeError('the trade rules wrap the fast (lazy picker) v3 planner')
    return type(f'TradeRules_{rules or "off"}_VPTOv3', (TradeRulesMixin, base), {'TR_RULES': rules})


def make_trade_planner(arg, rng, dtype=None, rules: str = ''):
    """``vpto_perf_v3.make_fast_planner(arg, rng, dtype)`` (same build, attestation and global kernel) with the trade
    rules ``rules`` in front."""
    from scripts.vpto_perf_v3 import make_fast_planner
    bot = make_fast_planner(arg, rng) if dtype is None else make_fast_planner(arg, rng, dtype)
    bot.__class__ = rules_class(type(bot), rules)
    rebind_choose(bot)
    bot._tr_state()
    return bot


def rebind_choose(bot):
    """Route the instance ``choose`` through the recomposed class. ``tiles_value_v3.bind_planner`` wraps the bound
    ``choose`` of the class the bot had at build time in an instance attribute (bind the decision's view to the v3
    net, then decide); rebuild that wrapper around the current class's ``choose`` so the mixin sees every decision."""
    if 'choose' not in vars(bot) or not hasattr(bot.net, 'bind'):
        raise ValueError('expected the v3 serving net\'s bound choose on the fast seat')
    serving = bot.net

    def bound_choose(view, seat, *args, **kwargs):
        serving.bind(view)
        return type(bot).choose(bot, view, seat, *args, **kwargs)

    bot.choose = bound_choose
    return bot


def play(stem: str, seed: int, dtype: str, rules: str, seats=None):
    """One seeded native self-play game of four seats (``rules`` at ``seats``, default all four; the others are the
    stock fast seat): (action-trace sha256, bots). Every move goes through ``Game.apply`` (engine legality)."""
    import hashlib
    import json
    import random

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    seats = range(4) if seats is None else seats
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [make_trade_planner(stem, random.Random(seed * 17 + i + 1), dtype, rules if i in seats else '')
            for i in range(4)]
    digest = hashlib.sha256()
    while game.winner is None and game.turn < 1000:
        seat = game.current
        action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
        digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
    digest.update(json.dumps([game.winner, game.turn]).encode())
    return digest.hexdigest(), bots


def traces(stem: str, seed: int, games: int, dtype: str, rules: str) -> list[str]:
    """``vpto_perf_v3.traces`` for this seat itself (``openhex_arena.bind_tiles`` qualification)."""
    return [play(stem, s, dtype, rules)[0] for s in range(seed, seed + games)]


def _seat(rules, *, client, color, seed, arg, counting=True):
    import random

    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    make_trade_planner(arg, random.Random(0), rules=rules)   # fail closed at seat construction
    made = []

    def factory(derived_seed):
        bot = make_trade_planner(arg, random.Random(derived_seed), rules=rules)
        made.append(bot)
        return bot

    driver = policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)
    bridge = driver.bridge
    end = bridge.end_game

    def end_game(game_id):
        # Descriptive per-game rule counters, sealed in the receipt row's diagnostics of our seat (never gating).
        diagnostics = getattr(bridge, 'diagnostics', None)
        if diagnostics is not None:
            for bot in made:
                diagnostics.append({'decision': 'trade_rules', 'trade_rules': {'rules': rules, **bot.tr_stats}})
        made.clear()
        return end(game_id)

    bridge.end_game = end_game
    return driver


def make_r16_vp_to_v3_trade_a_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the fast seat with rule A (same counted bridge, seat seed and derived seeds)."""
    return _seat('A', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r16_vp_to_v3_trade_ab_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the fast seat with rules A and B."""
    return _seat('AB', client=client, color=color, seed=seed, arg=arg, counting=counting)


def make_r16_vp_to_v3_trade_abc_seat(*, client, color, seed, arg, counting: bool = True):
    """Arena plugin factory: the fast seat with rules A, B and C."""
    return _seat('ABC', client=client, color=color, seed=seed, arg=arg, counting=counting)
