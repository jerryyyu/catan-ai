"""Opt-in leader-aware trade answers for the Release 15 candidate. Arena candidate only.

Release 15 answers an opponent's trade offer in ``UnifiedPlanner.choose`` (``'reject_trade' in kinds``): accept when
our fitted hand score after the trade (``_trade_value``, on the card-counted world) beats the score before; the
proposer is ignored (the clone answer head, ``openhex_tuned`` switch A, is off). ``TradeAnswerMixin`` is composed in
front of the built Release 15 planner's class (``answer_class``); no pinned file is edited. With ``TA`` None it is
Release 15 move for move. Release 15's own ``choose`` always runs first, so planner state evolves as in Release 15;
only the returned answer can differ, and only at a ``trade_response`` decision where accepting is legal.

Two arms (declared 2026-12-14, before any game of experiments/trade-answers-r15-dev.json):

* ``rule``: decline any offer whose proposer is a public leader, ``leader(view, owner)``: public points >=
  ``RULE_POINTS`` (8), or public points >= ``RULE_POINTS_DEV`` (7) while holding >= ``RULE_DEV`` (1) development
  card (public count). Otherwise Release 15's answer is unchanged. Offers we make already refuse seats at >= 8
  (``openhex_tuned.ranked_offers``); this is the same defence on the answering side.
* ``value``: replace Release 15's answer with a t15c value-net comparison (``value_answer``). On the seat's
  card-counted world (``self._world(view)``: public board, our exact hand, opponents' hands estimated from public
  history, their development cards as placeholders; the world ``devcard_planner`` plans on) build the decline world
  (unchanged) and the accept world (the declared cards moved between our hand and the proposer's counted hand,
  the proposer's counts floored at 0). Encode both from our seat and from the proposer's seat (``encode_world`` is
  seat-relative and reads only that world: no hidden state) and score all four rows with the planner's own value net
  in one batch. Accept iff ``our_gain > 0`` and ``owner_gain <= our_gain + VALUE_MARGIN`` (0), where a gain is
  sigmoid(logit accept) - sigmoid(logit decline). Limitation: from the proposer's seat its own hand is our counted
  estimate and its development cards are the world's placeholders (both identical in the two worlds compared).
"""
from __future__ import annotations

import math

# Declared 2026-12-14 before any game of experiments/trade-answers-r15-dev.json.
RULE_POINTS = 8       # decline offers from a seat at >= this many public points
RULE_POINTS_DEV = 7   # ... or at >= this many public points while holding >= RULE_DEV development cards
RULE_DEV = 1
VALUE_MARGIN = 0.0    # value arm: accept only if owner_gain <= our_gain + VALUE_MARGIN (and our_gain > 0)
ARMS = ('rule', 'value')


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def leader(view, owner: int) -> bool:
    """The rule arm's trigger on public information only (public points, public development-card count)."""
    p = view.players[owner]
    return p.public_points >= RULE_POINTS or (p.public_points >= RULE_POINTS_DEV and p.development_count >= RULE_DEV)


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


def arm_answer(arm, planner, view, seat, served) -> dict:
    """The arm's answer to an answerable offer given Release 15's ``served`` answer (pure)."""
    accept, reject = answer_options(view)
    if arm == 'rule':
        return reject if served == accept and leader(view, view.trade_offer['owner']) else served
    if arm == 'value':
        return accept if value_answer(planner, view, seat)['accept'] else reject
    raise ValueError(f'unknown trade-answer arm {arm!r}')


class TradeAnswerMixin:
    """In front of the Release 15 planner class; ``TA`` None is the base planner action for action."""

    TA: str | None = None

    def _ta_state(self):
        if not hasattr(self, 'ta_stats'):
            self.ta_stats = {'answers': 0, 'served_accepts': 0, 'arm_accepts': 0, 'flips': 0}
        return self.ta_stats

    def admission_identity(self):
        ident = super().admission_identity()
        if self.TA == 'rule':
            ident['trade_answers'] = f'rule: decline pp>={RULE_POINTS} or (pp>={RULE_POINTS_DEV} and dev>={RULE_DEV})'
        elif self.TA == 'value':
            ident['trade_answers'] = f'value: our_gain>0 and owner_gain<=our_gain+{VALUE_MARGIN}'
        else:
            ident['trade_answers'] = 'off'
        return ident

    def choose(self, view, seat):
        served = super().choose(view, seat)
        if self.TA is None:
            return served
        options = answer_options(view)
        if options is None:
            return served
        stats = self._ta_state()
        answer = arm_answer(self.TA, self, view, seat, served)
        stats['answers'] += 1
        stats['served_accepts'] += served == options[0]
        stats['arm_accepts'] += answer == options[0]
        stats['flips'] += answer != served
        return dict(answer)


_CLASSES: dict = {}


def answer_class(base, arm: str | None):
    """``base`` with ``TradeAnswerMixin`` in front (cached per base and arm)."""
    if arm is not None and arm not in ARMS:
        raise ValueError(f'unknown trade-answer arm {arm!r}')
    key = (base, arm)
    if key not in _CLASSES:
        _CLASSES[key] = type(f'TradeAnswer_{arm or "off"}_{base.__name__}', (TradeAnswerMixin, base), {'TA': arm})
    return _CLASSES[key]


ENABLED = True   # tests switch the arms off to compare with Release 15 move for move


def attach(bot, arm: str):
    """Recompose a built Release 15 planner in place (constructor, RNG draws and weights untouched)."""
    bot.__class__ = answer_class(type(bot), arm if ENABLED else None)
    bot._ta_state()
    return bot
