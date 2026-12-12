"""Critic-driven domestic trades on the production bot (experiments/openhex-critic-trades-*.json); never served.

``planner_pv2_tiles_va_p1_oh_et_t12s_ct*`` are the served ``planner_pv2_tiles_va_p1_oh_et_t12s``
(``openhex_tuned.OpenHexTunedP1T12sPlanner``: P1 setup net, E and T on, the t12s actions-phase value net) with three
switches. With every switch off the planner is the served bot action for action.

* **P (critic proposer).** The t12s value net is the critic. At every actions-phase decision of our turn (the
  decision offers ``end_turn``) the planner enumerates domestic offers over the cards we hold, in the shapes
  ``1:1``, ``2:1``, ``1+1:1`` and ``1:2``, each to every seat that is not on ``LEADER_POINTS`` public points and whose
  card-counted hand holds the requested cards with chance at least ``MIN_HOLD`` (the estimate over the count asked).
  For each (offer, seat) it scores our gain, P(we win) on the afterstate minus P(we win) now, encoded from our
  seat, and the recipient's gain, the same difference encoded from the recipient's seat on the same card-counted
  world (``encode_world(world, recipient)``: public board, public counts, the recipient's card-counted hand, our own
  hand). An offer is Pareto-positive when our gain is above zero and the recipient's estimated gain is at least zero;
  the recipient named is the one with the largest estimated gain. Pareto-positive offers are proposed best first by
  our gain, at most ``PROPOSALS_PER_POINT`` per decision point (a decision point is our turn plus our piece and
  development-card counts, so it moves on after every build, buy or play and the offers are re-evaluated), and
  never the same give/receive twice in one turn. With P on, T's end-of-turn acceptance-weighted offers are not
  made: P replaces the production proposer rather than adding a second one. OpenHex shows an offer to every seat and
  the driver confirms with an acceptor: for a P offer only a seat for which the offer was Pareto-positive and under
  ``LEADER_POINTS`` is confirmable (``offer_partners``, passed by the bridge as ``partners`` to
  ``tools/openhex/client.SeatDriver``); with no such acceptor the offer is cancelled.
* **A1 (reject).** Every domestic offer to us is rejected.
* **A2 (critic answer gate).** An offer is accepted only when our critic gain is above zero and at least the
  proposer's estimated critic gain (the same two encodings, from our seat and from the proposer's).

Information: every input is the ``Observation`` (public board and events, our own hand); opponents' hands are the
card-counted estimates of ``UnifiedPlanner._world``, never true hidden hands. For each trade the counterparty's
estimate is conditioned on holding the bundle it would pay, at its public hand size (``condition_hand``); the same
conditioned world is the before and after baseline, and the trade moves exactly the two bundles (card totals are
conserved). A bundle larger than the counterparty's public hand is skipped. Legality: an offer is returned only if
``offer_legal`` (the engine's ``_offer_trade`` checks on the observed position) passes, and an answer only if it is in
``view.actions``; otherwise the served path decides.
"""
from __future__ import annotations

import json

from .encoding import encode_world
from .engine import RESOURCES, Resource
from .openhex_tuned import OpenHexTunedP1T12sPlanner
from .purchase_scoring import _sigmoid
from .unified_planner import LEADER_POINTS

# Declared before any game (experiments/openhex-critic-trades-*.json).
PROPOSALS_PER_POINT = 2     # offers per decision point
MIN_HOLD = 0.5              # a recipient's card-counted chance of holding the requested cards
SHAPES = ('1:1', '2:1', '1+1:1', '1:2')
SWITCHES = ('P', 'A1', 'A2')


def offer_legal(view, seat, offer):
    """The engine's ``_offer_trade`` checks on the observed position (our turn's actions phase, our real hand)."""
    if not isinstance(offer, dict) or offer.get('type') != 'offer_trade' or set(offer) != {'type', 'recipient', 'give', 'receive'}:
        return False
    if view.phase != 'actions' or view.seat != seat:
        return False
    if not any(a['type'] == 'end_turn' for a in view.actions):
        return False
    rec = offer['recipient']
    if type(rec) is not int or rec not in range(len(view.players)) or rec == seat:
        return False
    names = {r.value for r in RESOURCES}
    for side in ('give', 'receive'):
        bundle = offer[side]
        if not isinstance(bundle, dict) or not bundle:
            return False
        if any(r not in names or type(n) is not int or not 1 <= n <= 19 for r, n in bundle.items()):
            return False
    if set(offer['give']) & set(offer['receive']):
        return False
    hand = view.players[seat].resources
    return all(hand[Resource(r)] >= n for r, n in offer['give'].items())


def offer_shapes(hand):
    """[(give, receive)] as {Resource: n} pairs over ``SHAPES`` for the cards in ``hand``."""
    out = []
    held = [r for r in RESOURCES if hand[r] >= 1]
    for a in held:
        for b in RESOURCES:
            if b == a:
                continue
            out.append(({a: 1}, {b: 1}))
            if hand[a] >= 2:
                out.append(({a: 2}, {b: 1}))
            out.append(({a: 1}, {b: 2}))
    for i, a in enumerate(held):
        for c in held[i + 1:]:
            for b in RESOURCES:
                if b not in (a, c):
                    out.append(({a: 1, c: 1}, {b: 1}))
    return out


def _bundle_key(bundle):
    return tuple(sorted((r.value if isinstance(r, Resource) else r, n) for r, n in bundle.items()))


def _offer_key(offer):
    return json.dumps([offer['give'], offer['receive']], sort_keys=True)


def condition_hand(estimate, total, need):
    """``estimate`` ({Resource: expected count}) conditioned on holding ``need`` at the public hand size ``total``.

    Each resource keeps at least ``need``; the remaining ``total - sum(need)`` cards are spread over the resources in
    proportion to the estimate's excess over ``need`` (uniformly when there is none), so the result sums to ``total``.
    An estimate that already covers ``need`` and sums to ``total`` is returned unchanged. None when ``sum(need)``
    exceeds ``total`` (impossible for that hand size)."""
    needed = sum(need.values())
    if needed > total:
        return None
    rest = total - needed
    excess = {r: max(estimate[r] - need.get(r, 0), 0.0) for r in RESOURCES}
    mass = sum(excess.values())
    if mass > 0:
        return {r: need.get(r, 0) + rest * excess[r] / mass for r in RESOURCES}
    return {r: need.get(r, 0) + rest / len(RESOURCES) for r in RESOURCES}


class CriticTradePlanner(OpenHexTunedP1T12sPlanner):
    """The served P1+E+T+t12s with the switches P, A1, A2 (module docstring)."""

    E = T = True
    A = False
    P = A1 = A2 = False

    def __init__(self, rng=None, **kw):
        if self.A1 and self.A2:
            raise ValueError('A1 and A2 are alternative answer policies')
        super().__init__(rng, **kw)
        self.critic_stats = {'proposals': 0, 'proposal_points': 0, 'answers_accepted': 0, 'answers_rejected': 0,
                             'answers_fallback': 0, 'illegal_suppressed': 0}
        self._ct_turn, self._ct_made, self._ct_points = None, set(), {}
        self._ct_cache = None
        self._ct_partners = {}

    def admission_identity(self):
        ident = super().admission_identity()
        ident['critic_switches'] = '+'.join(k for k in SWITCHES if getattr(self, k)) or 'off'
        return ident

    # ----------------------------------------------------------------------------------- critic
    def _win_probs(self, rows):
        return [_sigmoid(v) for v in self._logits(rows)] if rows else []

    def trade_gains(self, game, view, pairs):
        """[(our gain, other gain) or None] for ``pairs`` of (seat, other, we_give, we_get), critic win probability.

        The other seat's card-counted hand is first conditioned on holding ``we_get`` at its public hand size
        (``condition_hand``); that conditioned world is the baseline before the trade and the trade moves exactly the
        two bundles, so both sides' card totals are conserved. None when the bundle is impossible for the other seat's
        hand size or we do not hold ``we_give``."""
        rows, plan = [], []
        bases = {}
        for seat, other, give, get in pairs:
            mine = game.players[seat].resources
            total = view.players[other].resource_count
            cond = condition_hand(game.players[other].resources, total, get)
            if cond is None or any(mine[r] < n for r, n in give.items()):
                plan.append(None)
                continue
            key = (seat, other, _bundle_key(get))
            saved = (game.players[seat].resources, game.players[other].resources)
            if key not in bases:
                game.players[other].resources = cond
                bases[key] = (len(rows), len(rows) + 1)
                rows.append(encode_world(game, seat))
                rows.append(encode_world(game, other))
            after_me, after_other = dict(mine), dict(cond)
            for r, n in give.items():
                after_me[r] -= n
                after_other[r] += n
            for r, n in get.items():
                after_other[r] -= n
                after_me[r] += n
            game.players[seat].resources, game.players[other].resources = after_me, after_other
            plan.append((bases[key], (len(rows), len(rows) + 1)))
            rows.append(encode_world(game, seat))
            rows.append(encode_world(game, other))
            game.players[seat].resources, game.players[other].resources = saved
        probs = self._win_probs(rows)
        out = []
        for item in plan:
            if item is None:
                out.append(None)
                continue
            (b0, b1), (a0, a1) = item
            out.append((probs[a0] - probs[b0], probs[a1] - probs[b1]))
        return out

    # ----------------------------------------------------------------------------------- P: proposals
    def ranked_critic_offers(self, view, seat):
        """[(our gain, partner gain, offer)] Pareto-positive, best first by our gain.

        Every seat under ``LEADER_POINTS`` whose public hand size allows the requested bundle is scored; the seats for
        which the offer is Pareto-positive are the offer's confirmable partners (``offer_partners``). The named
        recipient is the partner with the largest estimated gain among those holding the ask with chance >=
        ``MIN_HOLD``; an offer without such a recipient is not proposed."""
        game = self._world(view)
        hand = view.players[seat].resources
        recs = [s for s in range(len(game.players))
                if s != seat and game.players[s].public_points < LEADER_POINTS]
        pairs = []
        for give, get in offer_shapes(hand):
            for rec in recs:
                pairs.append((seat, rec, give, get))
        best, partners = {}, {}
        for (_, rec, give, get), gains in zip(pairs, self.trade_gains(game, view, pairs)):
            if gains is None:
                continue
            mine, theirs = gains
            if mine <= 0 or theirs < 0:
                continue
            k = (_bundle_key(give), _bundle_key(get))
            partners.setdefault(k, set()).add(rec)
            held = game.players[rec].resources
            if not all(min(1.0, held[r] / n) >= MIN_HOLD for r, n in get.items()):
                continue
            if k not in best or theirs > best[k][1]:
                best[k] = (mine, theirs, {'type': 'offer_trade', 'recipient': rec,
                                          'give': {r.value: n for r, n in give.items()},
                                          'receive': {r.value: n for r, n in get.items()}})
        for k, row in best.items():
            self._ct_partners[_offer_key(row[2])] = sorted(partners[k])
        return sorted(best.values(), key=lambda t: (-t[0], json.dumps(t[2], sort_keys=True)))

    def offer_partners(self, offer):
        """Engine seats a P offer may be confirmed with (OpenHex shows it to every seat): the seats for which it was
        Pareto-positive and under ``LEADER_POINTS``. None for any offer P did not make (the client's default)."""
        if not self.P or not isinstance(offer, dict) or offer.get('type') != 'offer_trade':
            return None
        return self._ct_partners.get(_offer_key(offer))

    def _decision_point(self, view, seat):
        me = view.players[seat]
        return (view.turn, len(me.settlements), len(me.cities), len(me.roads), me.development_count, me.knights,
                view.played_development)

    def _critic_offer(self, view, seat):
        if self._ct_turn != view.turn:
            self._ct_turn, self._ct_made, self._ct_points, self._ct_cache = view.turn, set(), {}, None
            self._ct_partners = {}
        point = self._decision_point(view, seat)
        if self._ct_points.get(point, 0) >= PROPOSALS_PER_POINT:
            return None
        hand = tuple(view.players[seat].resources[r] for r in RESOURCES)
        cache_key = (point, hand)
        if self._ct_cache is None or self._ct_cache[0] != cache_key:
            if point not in self._ct_points:
                self.critic_stats['proposal_points'] += 1
            self._ct_cache = (cache_key, self.ranked_critic_offers(view, seat))
        for _mine, _theirs, offer in self._ct_cache[1]:
            key = json.dumps([offer['give'], offer['receive']], sort_keys=True)
            if key in self._ct_made:
                continue
            if not offer_legal(view, seat, offer):
                self.critic_stats['illegal_suppressed'] += 1
                continue
            self._ct_made.add(key)
            self._ct_points[point] = self._ct_points.get(point, 0) + 1
            self.critic_stats['proposals'] += 1
            return offer
        return None

    def _end_of_turn_offer(self, view, seat, action):
        if self.P:
            return action   # P replaces T's end-of-turn offers
        return super()._end_of_turn_offer(view, seat, action)

    # ----------------------------------------------------------------------------------- A1 / A2: answers
    def answer_gains(self, view, seat):
        """(our gain, proposer's estimated gain) of accepting ``view.trade_offer``; the proposer's hand is conditioned
        on the bundle it offers (the public offer). (-1, 0) when the trade is impossible for either side."""
        offer = view.trade_offer
        owner = offer['owner']
        give = {Resource(r): n for r, n in offer['receive'].items()}    # what the owner receives comes from us
        get = {Resource(r): n for r, n in offer['give'].items()}
        gains = self.trade_gains(self._world(view), view, [(seat, owner, give, get)])[0]
        return (-1.0, 0.0) if gains is None else gains

    def _answer(self, view, seat):
        accept = next((a for a in view.actions if a['type'] == 'accept_trade'), None)
        reject = next((a for a in view.actions if a['type'] == 'reject_trade'), None)
        if reject is None:
            self.critic_stats['answers_fallback'] += 1
            return None
        if self.A2 and accept is not None:
            mine, theirs = self.answer_gains(view, seat)
            if mine > 0 and mine >= theirs:
                self.critic_stats['answers_accepted'] += 1
                return accept
        self.critic_stats['answers_rejected'] += 1
        return reject

    # ----------------------------------------------------------------------------------- choice
    def choose(self, view, seat):
        if (self.A1 or self.A2) and view.phase == 'trade_response' and view.trade_offer is not None:
            answer = self._answer(view, seat)
            if answer is not None and answer in view.actions:
                return answer
        if self.P and view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions):
            offer = self._critic_offer(view, seat)
            if offer is not None:
                return offer
        return super().choose(view, seat)


def make(switches, rng=None, **kw):
    """``CriticTradePlanner`` with the switches named in ``switches`` ('P', 'A1', 'A2' joined by '+'; '' for none)."""
    on = set(filter(None, switches.split('+')))
    if on - set(SWITCHES):
        raise ValueError(f'unknown critic switches {switches!r}')
    name = 'CriticTrade_' + ('_'.join(k for k in SWITCHES if k in on) or 'off')
    return type(name, (CriticTradePlanner,), {k: k in on for k in SWITCHES})(rng, **kw)
