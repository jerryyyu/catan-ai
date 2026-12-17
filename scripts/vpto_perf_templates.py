"""Offline trade templates. Only the index maps survive a decision."""
from functools import lru_cache
from struct import Struct

import numpy as np

from catan_ai import encoding as enc

_ROW = Struct('=1324d')


@lru_cache(maxsize=4)
def _indices(delta):
    idx = np.arange(1324)
    # The first eight vertex fields are building pairs, followed by static ports.
    for start, count, stride, width in ((enc._OFF_VERTS, 54, 14, 2),
                                        (enc._OFF_EDGES, 72, 4, 1),
                                        (enc._OFF_PLAYERS, 1, 108, 27)):
        block = idx[start:start + count * stride].reshape(count, stride)[:, :4 * width]
        block[:] = np.roll(block, -delta * width, axis=1)
    idx.flags.writeable = False
    return idx


def templates(world, actor, observers):
    """Yield independent float64 rows from one actor's inferred world, never a live table."""
    if enc.size() != 1324 or len(world.players) != 4:
        raise ValueError('expected four-seat v2 base rows')
    base = np.frombuffer(_ROW.pack(*enc.encode_world(world, actor)), dtype='=f8')
    gb = enc._G0_OWN_CARDS
    for seat in observers:
        if seat == actor:
            yield base.copy()
            continue
        row = base[_indices((seat - actor) % 4)]
        row[gb:gb + 5] = 0
        for card, _ in world.players[seat].development:
            row[gb + enc._CARD_INDEX[card]] += 1
        pb = enc._OFF_PLAYERS
        generic = 0.75 if row[pb + 20] else 1.0
        for r in range(5):
            row[gb + 5 + r] = 0.5 if row[pb + 21 + r] else generic
        row[gb + 11 + actor] = 0
        row[gb + 11 + seat] = 1
        yield row
