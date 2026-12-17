"""Opt-in bounded native reconstruction of stored end-turn rows. No serving hooks."""
from operator import index

import numpy as np

from tools.openhex import v3_accel as native


def _context(col):
    v = tuple(map(int, col))
    return native.V3Context(played=tuple(v[i:i + 3] for i in range(0, 12, 3)),
                            phase='actions', rolled=True, played_development=bool(v[17]),
                            free_roads=v[18], offer=None, pending_vertex=None, bought=v[12:17])


def extend_columns(x, ctx, *, build_dir=native.DEFAULT_BUILD, chunk=1024):
    """Reconstruct v3 features from stored float16 rows and 19 public context bytes.

    Sort only the context keys and row indices. Each native call sees one
    context and at most chunk rows. Cast straight from double to half to
    avoid double rounding through float32. Restore original order by scatter.
    """
    chunk = index(chunk)
    if chunk < 1:
        raise ValueError('chunk must be positive')
    x, ctx = np.asarray(x), np.asarray(ctx)
    if x.ndim != 2 or x.shape[1] != native.V2_WIDTH or x.dtype != np.float16:
        raise ValueError('expected float16 [n,1324] stored inputs')
    if ctx.shape != (len(x), 19) or ctx.dtype != np.uint8 or np.any(ctx[:, 17] > 1):
        raise ValueError('expected uint8 [n,19] context with a binary played flag')
    out = np.empty((len(x), native.WIDTH), np.float16)
    if not len(x):
        return out
    keys = np.ascontiguousarray(ctx).view('V19').ravel()
    order = np.argsort(keys, kind='stable')
    ordered = keys[order]
    stops = np.flatnonzero(ordered[1:] != ordered[:-1]) + 1
    start = 0
    for stop in (*stops, len(order)):
        context = _context(ctx[order[start]])
        for pos in range(start, stop, chunk):
            ids = order[pos:min(pos + chunk, stop)]
            out[ids] = native.extend_v3(x[ids], context, dtype='float64', build_dir=build_dir)
        start = stop
    return out
