"""Value-net answers to an opponent's trade offer (since Release 16).

The planner below always answers first, so its state evolves unchanged; only the returned answer can differ. On the
seat's card-counted world, the accept world moves the declared cards between our hand and the proposer's counted hand.
Both worlds are encoded from our seat and from the proposer's seat (no hidden state) and scored by the planner's own
value net. Accept iff we gain, and the proposer gains no more than we do.
"""
from __future__ import annotations

import math

from scripts.compose import compose

VALUE_MARGIN = 0.0    # accept only if owner_gain <= our_gain + VALUE_MARGIN (and our_gain > 0)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def answer_options(view):
    """(accept, reject) actions of a trade response, or None when this is not an answerable offer."""
    if view.phase != 'trade_response' or view.trade_offer is None:
        return None
    accept = next((a for a in view.actions if a['type'] == 'accept_trade'), None)
    reject = next((a for a in view.actions if a['type'] == 'reject_trade'), None)
    if accept is None or reject is None:
        return None
    return accept, reject


def accept_world(world, seat, offer):
    """``world`` after the offer: the proposer's ``give`` moves to us and our ``receive`` moves to the proposer."""
    from catan_ai.engine import Resource
    child = world.clone()
    me, owner = child.players[seat], child.players[offer['owner']]
    for r, n in offer['give'].items():
        owner.resources[Resource(r)] = max(owner.resources[Resource(r)] - n, 0)
        me.resources[Resource(r)] += n
    for r, n in offer['receive'].items():
        me.resources[Resource(r)] -= n
        owner.resources[Resource(r)] += n
    return child


def value_answer(planner, view, seat) -> dict:
    """The value arm's pure decision (no planner state touched): {'accept': bool, 'ours': (before, after),
    'owner': (before, after), 'our_gain', 'owner_gain'}."""
    from catan_ai.encoding import encode_world
    offer = view.trade_offer
    owner = offer['owner']
    world = planner._world(view)
    after = accept_world(world, seat, offer)
    rows = [encode_world(world, seat), encode_world(after, seat), encode_world(world, owner), encode_world(after, owner)]
    seat_rows = getattr(getattr(planner, 'net', None), 'seat_rows', None)
    if seat_rows is None:
        p = [_sigmoid(x) for x in planner._logits(rows)]
    else:   # an encoder-v3 net (tiles_value_v3.V3ServingNet) needs each row's perspective for its public context
        ours = planner._logits(rows[:2])
        with seat_rows(owner):
            theirs = planner._logits(rows[2:])
        p = [_sigmoid(x) for x in [*ours, *theirs]]
    our_gain, owner_gain = p[1] - p[0], p[3] - p[2]
    return {'accept': our_gain > 0 and owner_gain <= our_gain + VALUE_MARGIN, 'ours': (p[0], p[1]),
            'owner': (p[2], p[3]), 'our_gain': our_gain, 'owner_gain': owner_gain}


class TradeAnswerMixin:
    def admission_identity(self):
        return {**super().admission_identity(),
                'trade_answers': f'value: our_gain>0 and owner_gain<=our_gain+{VALUE_MARGIN}'}

    def choose(self, view, seat):
        served = super().choose(view, seat)
        options = answer_options(view)
        if options is None:
            return served
        accept, reject = options
        answer = accept if value_answer(self, view, seat)['accept'] else reject
        self.ta_stats['answers'] += 1
        self.ta_stats['served_accepts'] += served == accept
        self.ta_stats['arm_accepts'] += answer == accept
        self.ta_stats['flips'] += answer != served
        return dict(answer)


def attach(bot):
    bot.ta_stats = {'answers': 0, 'served_accepts': 0, 'arm_accepts': 0, 'flips': 0}
    return compose(bot, TradeAnswerMixin)
