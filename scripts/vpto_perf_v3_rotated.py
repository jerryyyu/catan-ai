"""Opt-in trade batches for a dedicated single-threaded offline v3 worker."""
from collections import Counter
from contextlib import contextmanager
from threading import current_thread, main_thread
from unittest.mock import patch

import numpy as np

from catan_ai import encoding as enc
from scripts import vpto_perf_v3 as v3
from scripts.vpto_perf_templates import templates

_ORIGINAL = v3.offer_batches


def _hand(seat, observer):
    start = enc._OFF_PLAYERS + 27 * ((seat - observer) % 4) + v3.HAND
    return slice(start, start + 6)


def offer_batches(world, actor, cands, extend_for):
    """Encode one counted projection. Keep v3 context, order and batch shape per observer."""
    counts = Counter(rec for _, _, rec in cands)
    if len(world.players) != 4 or actor in counts:
        raise ValueError('expected four seats and distinct trade partners')
    seats = [actor, *sorted(counts)]
    counts[actor] = len(cands)
    batches = {}
    for s, base in zip(seats, templates(world, actor, seats), strict=True):
        row = extend_for(s, [base])
        if row.shape != (1, enc.size() + 473) or row.dtype != np.float64:
            raise ValueError('unexpected v3 template')
        batches[s] = np.repeat(row, 1 + counts[s], axis=0)

    # For a fixed audience only the two hands and bank change. Transfer
    # those values, never the actor's context or development card fields.
    own = _hand(actor, actor)
    bank = slice(v3.BANK, v3.BANK + 5)
    offsets = {s: (_hand(s, actor), _hand(actor, s)) for s in seats[1:]}
    cursor = dict.fromkeys(seats, 0)
    original = [p.resources for p in world.players]
    for i, (give, get, rec) in enumerate(cands, 1):
        hands = original.copy()
        hands[actor] = original[actor].copy()
        hands[rec] = original[rec].copy()
        for resource, n in give.items():
            hands[actor][resource] -= n
            hands[rec][resource] += n
        hands[actor][get] += 1
        hands[rec][get] -= 1
        src = batches[actor][i]
        v3._patch(src, hands, actor, (actor, rec))
        cursor[rec] += 1
        dst = batches[rec][cursor[rec]]
        recipient, proposer = offsets[rec]
        dst[own] = src[recipient]
        dst[proposer] = src[own]
        dst[bank] = src[bank]
    return list(batches.items())


@contextmanager
def rotated_offers(*, verify=False):
    """Scope the substitution to a serial benchmark. Verification runs both builders."""
    if current_thread() is not main_thread() or v3.offer_batches is not _ORIGINAL:
        raise RuntimeError('requires a dedicated serial worker')
    stats = Counter()

    def build(world, actor, cands, extend_for):
        if current_thread() is not main_thread():
            raise RuntimeError('unexpected concurrent offer evaluation')
        rows = offer_batches(world, actor, cands, extend_for)
        if verify:
            reference = _ORIGINAL(world, actor, cands, extend_for)
            for (s, x), (t, y) in zip(rows, reference, strict=True):
                if s != t or x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
                    raise ValueError('rotated offer mismatch')
        stats['calls'] += 1
        stats['candidates'] += len(cands)
        stats['rows'] += sum(len(x) for _, x in rows)
        return rows

    with patch.object(v3, 'offer_batches', build):
        yield stats
