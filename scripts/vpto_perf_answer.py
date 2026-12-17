"""Offline trade answers for a dedicated serial worker. No change on import."""
from contextlib import contextmanager

from catan_ai import encoding as enc
from catan_ai.engine import Resource
from catan_ai.numeric import csum
from scripts import trade_answers_r15 as ta

_ORDER = (Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE)


def answer_rows(world, seat, offer, *, rotate=False):
    """Use the actor's counted world for both perspectives, including the owner's estimate."""
    owner = offer['owner']
    after = ta.accept_world(world, seat, offer)
    hands = [player.resources for player in after.players]
    # The estimated giver can be short. accept_world floors that hand, so even
    # a player-to-player transfer may change the estimated bank. Keep csum order.
    bank = [max(19 - csum(h[r] for h in hands), 0) / 19 for r in _ORDER]
    fields = {}
    for s in (seat, owner):
        h = hands[s]
        fields[s] = [csum(h.values()) / 19, *(h[r] / 19 for r in _ORDER)]

    rows = []
    observers = (seat, owner)
    if rotate:
        from scripts.vpto_perf_templates import templates
        inputs = templates(world, seat, observers)
    else:
        inputs = (enc.encode_world(world, s) for s in observers)
    for observer, before in zip(observers, inputs, strict=True):
        accepted = before.copy()
        for s, values in fields.items():
            start = enc._OFF_PLAYERS + 27 * ((s - observer) % 4) + 9
            accepted[start:start + 6] = values
        accepted[enc._G0_OWN_CARDS + 15:enc._G0_OWN_CARDS + 20] = bank
        rows.extend((before, accepted))
    return rows


def value_answer(planner, view, seat):
    """Match trade_answers_r15.value_answer including batch boundaries and v3 seat rotation."""
    offer = view.trade_offer
    rows = answer_rows(planner._world(view), seat, offer,
                       rotate=getattr(planner, "offline_rotate_trades", False))
    rotate = getattr(getattr(planner, 'net', None), 'seat_rows', None)
    if rotate is None:
        logits = planner._logits(rows)
    else:
        ours = planner._logits(rows[:2])
        with rotate(offer['owner']):
            logits = [*ours, *planner._logits(rows[2:])]
    p = [ta._sigmoid(x) for x in logits]
    gain, theirs = p[1] - p[0], p[3] - p[2]
    return dict(accept=gain > 0 and theirs <= gain + ta.VALUE_MARGIN, ours=tuple(p[:2]),
                owner=tuple(p[2:]), our_gain=gain, owner_gain=theirs)


@contextmanager
def fast_answers():
    """Process-wide opt-in for one serial offline worker only. Leave the original choose and stats intact."""
    original = ta.value_answer
    if original is value_answer:
        raise RuntimeError('fast answers already active')
    ta.value_answer = value_answer
    try:
        yield
    finally:
        ta.value_answer = original
