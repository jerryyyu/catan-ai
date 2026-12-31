"""Value-net trade offers (since Release 18), and the value-net discard search the endgame layer uses.

Offers: for each served shape and recipient, the accept world moves our ``give`` to the recipient and one requested
card to us. A pair qualifies iff ``our_gain > TO_MARGIN`` and ``recipient_gain <= our_gain`` (gains are P(win) after -
before from that seat). Each shape names the qualifying recipient with the largest ``our_gain`` (ties: lower seat);
shapes are ranked by it (ties: generator order).

Discards: score every multiset of the owed cards by our P(win) with the kept hand; above ``DC_CAP`` sets, keep the best
by the fitted score. The encoder reads hands, not the debt, so recomputing at a later step returns the same target.
"""
from __future__ import annotations

import math
import time

from scripts.compose import compose

TO_MARGIN = 0.0
DC_CAP = 500
RULE = f'to: offer iff our_gain>{TO_MARGIN} and recipient_gain<=our_gain; recipient argmax our_gain; rank by our_gain'


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def probs(planner, pairs):
    """P(win) of each (world, seat) pair: seat-relative encodings, one batch through the planner's value net."""
    from catan_ai.encoding import encode_world
    if not pairs:
        return []
    rows = [encode_world(w, s) for w, s in pairs]
    seat_rows = getattr(getattr(planner, 'net', None), 'seat_rows', None)
    if seat_rows is None:   # encoder-v2 nets (t15c): one batch, unchanged
        return [_sigmoid(x) for x in planner._logits(rows)]
    # An encoder-v3 net (tiles_value_v3.V3ServingNet) maps each row with its perspective's public context, as
    # trade_answers_r15.value_answer does for the proposer: one batch per seat, the seat's rows under seat_rows(seat).
    out = [0.0] * len(rows)
    for s in dict.fromkeys(s for _, s in pairs):
        idx = [i for i, (_, t) in enumerate(pairs) if t == s]
        with seat_rows(s):
            for i, x in zip(idx, planner._logits([rows[i] for i in idx])):
                out[i] = _sigmoid(x)
    return out


def qualifying_offers(gains):
    """[(our_gain, offer)] best first, from (give, get, recipient, our gain, recipient gain) in generator order."""
    best = {}
    for give, get, rec, ours, theirs in gains:
        shape = tuple(sorted((r.value, n) for r, n in give.items())), get.value
        incumbent = best.setdefault(shape, None)
        if ours > TO_MARGIN and theirs <= ours and (incumbent is None or ours > incumbent[0]):
            best[shape] = ours, {'type': 'offer_trade', 'recipient': rec,
                                 'give': {r.value: n for r, n in give.items()}, 'receive': {get.value: 1}}
    return sorted((offer for offer in best.values() if offer is not None), key=lambda item: -item[0])


def candidates(planner, world, seat):
    """Every served (give, get, recipient) the recipient could pay for."""
    from catan_ai.engine import RESOURCES
    return [(give, get, rec)
            for give in planner._gives(world.players[seat].resources)
            for get in RESOURCES if get not in give
            for rec, player in enumerate(world.players)
            if rec != seat and player.resources[get] >= 1]


def to_ranked(planner, view, seat):
    """[(our_gain, offer)] best first (pure)."""
    game = planner._world(view)
    cands = candidates(planner, game, seat)
    if not cands:
        return []
    recs = sorted({rec for _, _, rec in cands})
    pairs = [(game, s) for s in (seat, *recs)]
    for give, get, rec in cands:
        child = game.clone()
        me, other = child.players[seat].resources, child.players[rec].resources
        for r, k in give.items():
            me[r] -= k
            other[r] += k
        me[get] += 1
        other[get] -= 1
        pairs += [(child, seat), (child, rec)]
    p = probs(planner, pairs)
    before = dict(zip((seat, *recs), p, strict=False))
    after = iter(p[1 + len(recs):])
    return qualifying_offers((give, get, rec, next(after) - before[seat], next(after) - before[rec])
                             for give, get, rec in cands)


def _steal_worlds(world, seat, victim):
    """[(weight, world)] after ``seat`` steals one card from ``victim``'s counted hand (unchanged if it is empty)."""
    hand = world.players[victim].resources
    total = sum(n for n in hand.values() if n > 0)
    if total <= 0:
        return [(1.0, world)]
    out = []
    for r, n in hand.items():
        if n <= 0:
            continue
        child = world.clone()
        child.players[victim].resources[r] -= 1
        child.players[seat].resources[r] += 1
        out.append((n / total, child))
    return out


def _discard_sets(hand, k):
    """Every tuple d (per ``RESOURCES``) with 0 <= d_r <= hand_r and sum k, lexicographic."""
    out = []

    def rec(i, left, cur):
        if i == len(hand):
            if left == 0:
                out.append(tuple(cur))
            return
        rest = sum(hand[i + 1:])
        for d in range(max(0, left - rest), min(hand[i], left) + 1):
            cur.append(d)
            rec(i + 1, left - d, cur)
            cur.pop()
    rec(0, k, [])
    return out


def dc_target(planner, view, seat):
    """(kept hand per ``RESOURCES``, number of sets scored) for the discard decision in ``view`` (pure)."""
    from catan_ai.engine import RESOURCES
    game = planner._world(view)
    hand = tuple(game.players[seat].resources[r] for r in RESOURCES)
    k = view.discard_remaining.get(seat, 0)
    sets = _discard_sets(hand, k)
    if len(sets) > DC_CAP:
        planner._scoring = True
        try:
            node = planner._make_plan_node(game, seat)
            fitted = [planner._eval_plan_node(node, seat, *(h - d for h, d in zip(hand, s)), 0) for s in sets]
        finally:
            planner._scoring = False
        keep = sorted(range(len(sets)), key=lambda i: (-fitted[i], i))[:DC_CAP]
        sets = [sets[i] for i in sorted(keep)]
    worlds = []
    for s in sets:
        child = game.clone()
        child.players[seat].resources = {r: h - d for r, h, d in zip(RESOURCES, hand, s)}
        worlds.append((child, seat))
    p = probs(planner, worlds)
    best = max(range(len(sets)), key=lambda i: (p[i], -i))
    return tuple(h - d for h, d in zip(hand, sets[best])), len(sets)


def dc_action(view, seat, target):
    """The discard step toward ``target``: the first resource (``RESOURCES`` order) still above it."""
    from catan_ai.engine import RESOURCES
    hand = view.players[seat].resources
    for r, t in zip(RESOURCES, target):
        if hand[r] > t:
            return {'type': 'discard', 'resource': r.value}
    return None


def _reachable(view, seat, target):
    from catan_ai.engine import RESOURCES
    hand = [view.players[seat].resources[r] for r in RESOURCES]
    return (all(h >= t for h, t in zip(hand, target))
            and sum(hand) - sum(target) == view.discard_remaining.get(seat, 0))


class ValueOfferMixin:
    def admission_identity(self):
        return {**super().admission_identity(), 'value_heuristics': RULE}

    def ranked_offers(self, view, seat):
        started = time.perf_counter()
        offers = self.rank_offers(view, seat)
        self.vh_stats['offer_calls'] += 1
        self.vh_stats['ms'].append(1000 * (time.perf_counter() - started))
        return offers

    def rank_offers(self, view, seat):
        return to_ranked(self, view, seat)


def attach(bot):
    bot.vh_stats = {'offer_calls': 0, 'ms': []}
    return compose(bot, ValueOfferMixin)
