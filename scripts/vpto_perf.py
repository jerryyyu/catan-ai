"""Offline R16-VP+TO probes. No registration or changes to served policies."""

from catan_ai import encoding as enc
from catan_ai.numeric import csum


def offer_rows(world, actor, candidates, *, rotate=False):
    """Build t15c float32 inputs in to_ranked order from the actor's inferred world.

    Candidates are (give, get, recipient) from the existing offer enumeration.
    Only hands change. Keep templates local to this decision and this observer.
    """
    import numpy as np

    resources = (enc._R_BRICK, enc._R_LUMBER, enc._R_WOOL, enc._R_GRAIN, enc._R_ORE)
    seats = [actor, *sorted({rec for _, _, rec in candidates})]
    if len(world.players) != 4 or actor in seats[1:]:
        raise ValueError('expected four seats and distinct trade partners')
    rows = np.empty((len(seats) + 2 * len(candidates), enc.size()), dtype=np.float32)
    templates = {}
    if rotate:
        from scripts.vpto_perf_templates import templates as rotated
        rows[:len(seats)] = list(rotated(world, actor, seats))
    for i, seat in enumerate(seats):
        if not rotate:
            rows[i] = enc.encode_world(world, seat)
        templates[seat] = rows[i]

    for i, (give, get, rec) in enumerate(candidates):
        hands = [p.resources for p in world.players]
        hands[actor] = hands[actor].copy()
        hands[rec] = hands[rec].copy()
        for res, count in give.items():
            hands[actor][res] -= count
            hands[rec][res] += count
        hands[actor][get] += 1
        hands[rec][get] -= 1

        start = len(seats) + 2 * i
        pair = rows[start:start + 2]
        pair[0], pair[1] = templates[actor], templates[rec]
        for s in (actor, rec):
            hand = hands[s]
            features = [csum(hand.values()) / 19, *(hand[r] / 19 for r in resources)]
            for row, seat in zip(pair, (actor, rec), strict=True):
                offset = enc._OFF_PLAYERS + 27 * ((s - seat) % 4) + 9
                row[offset:offset + 6] = features
        # Public estimates can be fractional. Preserve the encoder's summation order.
        for j, res in enumerate(resources):
            total = csum(tuple(hand[res] for hand in hands))
            pair[:, enc._G0_OWN_CARDS + 15 + j] = (19 - total) / 19 if total < 19 else 0.
    return rows


def ranked(planner, view, seat):
    """The t15c offer rule, preserving enumeration, recipient tie breaks and ordering."""
    from catan_ai.engine import RESOURCES
    from scripts.value_heuristics_r16 import TO_MARGIN, _sigmoid

    world = planner._world(view)
    candidates = [(give, get, rec)
                  for give in planner._gives(world.players[seat].resources)
                  for get in RESOURCES if get not in give
                  for rec, player in enumerate(world.players)
                  if rec != seat and player.resources[get] >= 1]
    if not candidates:
        return []
    rows = offer_rows(world, seat, candidates, rotate=getattr(planner, "offline_rotate_trades", False))
    probs = [_sigmoid(float(x)) for x in planner.net.logits(rows)]
    recipients = sorted({rec for _, _, rec in candidates})
    base = dict(zip(recipients, probs[1:1 + len(recipients)], strict=True))
    best = {}
    for i, (give, get, rec) in enumerate(candidates):
        offset = 1 + len(base) + 2 * i
        ours = probs[offset] - probs[0]
        theirs = probs[offset + 1] - base[rec]
        key = tuple(sorted((r.value, n) for r, n in give.items())), get
        previous = best.setdefault(key, None)
        if ours > TO_MARGIN and theirs <= ours and (previous is None or ours > previous[0]):
            best[key] = (ours, {'type': 'offer_trade', 'recipient': rec,
                                'give': {r.value: k for r, k in give.items()}, 'receive': {get.value: 1}})
    return sorted((v for v in best.values() if v is not None), key=lambda item: -item[0])


class OfferMixin:
    def ranked_offers(self, view, seat):
        import time

        stats = self._vh_state()
        started = time.perf_counter()
        offers = ranked(self, view, seat)
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (time.perf_counter() - started))
        return offers

    def admission_identity(self):
        return {**super().admission_identity(), 'offline_vpto': 'lazy-offer-v1'}


def make(*, client, color, seed, arg):
    """Separate offline seat. Retain the original seed factory and counted bridge."""
    import random

    from catan_ai.arena_tiles import attest, bound_dtype
    from scripts.value_swap_seat import FACTORY_BASES, make_planner
    from scripts.vpto_perf_picker import accelerated_class
    from tools.openhex.decide_counted import R14_POLICY, policy_seat

    if arg != 'checkpoints/value-t15c' or bound_dtype() != 'float32':
        raise ValueError('offline VP+TO requires declared float32 t15c')
    base = FACTORY_BASES['make_r16_vp_to_seat']

    def factory(derived_seed):
        bot = attest(make_planner(arg, random.Random(derived_seed), base=base))
        if bot.VH != 'to' or bot.read_history is not None:
            raise ValueError('expected the counted VP+TO factory with observation history')
        bot.__class__ = accelerated_class(type(bot))
        return bot

    factory(0)
    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, factory=factory)
