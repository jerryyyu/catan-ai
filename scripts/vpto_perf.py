"""Offline R16-VP+TO probes. No registration or changes to served policies."""

from catan_ai import encoding as enc
from catan_ai.numeric import csum


def offer_rows(world, actor, candidates):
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
    for i, seat in enumerate(seats):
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
