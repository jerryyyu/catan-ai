"""Encoder-v3 rows from the producer's stored v2 rows plus the 19 public-context integers (PR #534 ``ctx``).

``onpolicy_rows.public_context`` (``claude/gen500k-search-rec``) writes, per end-of-turn value row, ``CTX_COLUMNS``:
monopoly / year-of-plenty / road-building played per seat-relative player (12), own cards bought this turn by
encoder-v2 card order (5), played_development, free_roads. At an end_turn handoff the phase is ``actions``, the dice
were rolled, and there is no pending offer or setup vertex, so these 19 integers are exactly ``encoding_v3.context``
of the row's view, and ``encoding_v3.extend`` of the stored float16 v2 row gives the v3 row the encoder-v3 producer
(``value_rows_v3``) writes, bit for bit.

Two implementations, equal bit for bit (tests/test_v3_columns.py, on real positions and on random contexts):

* ``extend_grouped``: the reference. One ``encoding_v3.extend`` call per distinct context. Its cost grows with the
  number of distinct contexts in a shard (per-call overhead dominates small groups).
* ``extend_columns`` (used by the loader): one ``extend`` call over every row with the all-zero end-of-turn context
  (the board geometry, ~26k rows/s per core, which no context field touches at the actions phase), then the
  context-dependent columns recomputed for every row at once with each row's own context, by the same float64
  operations ``extend`` performs (played, held / pool belief, P(VP), pool, deck, played-this-turn, bought, playable,
  free roads). Its cost does not depend on context variety.
"""
import numpy as np

CTX_WIDTH = 19
V3_WIDTH = 1797


def _check(x, ctx):
    x, ctx = np.asarray(x), np.asarray(ctx)
    if x.dtype != np.float16 or x.ndim != 2 or ctx.shape != (len(x), CTX_WIDTH):
        raise ValueError('v3 rows take float16 [n, 1324] rows and [n, 19] contexts')
    if len(ctx) and ctx.min() < 0:
        raise ValueError('context integers are non-negative')
    return x, ctx


def context_of(col):
    """``encoding_v3.Context`` of one end-of-turn row from its 19 context integers."""
    from scripts.encoding_v3 import Context
    col = [int(v) for v in col]
    if len(col) != CTX_WIDTH or min(col) < 0:
        raise ValueError('a context row is 19 non-negative integers')
    played = tuple(tuple(col[3 * r:3 * r + 3]) for r in range(4))
    return Context(played=played, phase='actions', rolled=True, played_development=bool(col[17]),
                   free_roads=col[18], offer=None, pending_vertex=None, bought=tuple(col[12:17]))


def extend_grouped(x, ctx):
    """Reference: ``encoding_v3.extend`` per distinct context, cast to float16."""
    from scripts.encoding_v3 import extend
    x, ctx = _check(x, ctx)
    out = np.empty((len(x), V3_WIDTH), np.float16)
    if not len(x):
        return out
    uniq, inv = np.unique(ctx, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind='stable')
    for m in np.split(order, np.flatnonzero(np.diff(inv[order])) + 1):
        out[m] = np.asarray(extend(x[m], context_of(uniq[inv[m[0]]])), np.float64).astype(np.float16)
    return out


CHUNK = 8192   # rows per extend call: bounds the float64 temporaries (~0.3 GB) per shard in flight


def extend_columns(x, ctx, chunk=CHUNK):
    """[n, 1324] float16 v2 rows + [n, 19] contexts -> [n, 1797] float16 v3 rows (vectorized over contexts)."""
    x, ctx = _check(x, ctx)
    out = np.empty((len(x), V3_WIDTH), np.float16)
    for lo in range(0, len(x), chunk):
        out[lo:lo + chunk] = _extend_block(x[lo:lo + chunk], ctx[lo:lo + chunk])
    return out


def _extend_block(x, ctx):
    from scripts import encoding_v3 as e
    n = len(x)
    out = np.asarray(e.extend(x, context_of([0] * CTX_WIDTH)), np.float64)   # geometry + context-free columns
    xf = np.asarray(x, np.float64)
    c = ctx.astype(np.float64)
    # the context-dependent block of encoding_v3.extend, with per-row context arrays (root_own/root_knights None)
    pcols = e.P0 + np.arange(4) * 27
    dev_counts = np.rint(xf[:, pcols + 8] * 25)
    knights = np.rint(xf[:, pcols + 7] * 14)
    own = np.rint(xf[:, e.G0:e.G0 + 5])
    delta = own - own
    bought_line = np.clip(delta, 0, None)
    played_line = np.clip(-delta[:, 2:5], 0, None)
    knights_line = np.clip(knights[:, 0] - knights[:, 0], 0, None)
    played = c[:, :12].reshape(n, 4, 3).copy()
    played[:, 0, :] += played_line
    px = out[:, e.XP0:e.XG0].reshape(n, 4, e.PX)
    px[:, :, e.P_PLAYED:e.P_PLAYED + 3] = played / 2
    pool = np.empty((n, 5))
    pool[:, 0] = e.DECK[0] - own[:, 0]
    pool[:, 1] = e.DECK[1] - own[:, 1] - knights.sum(1)
    pool[:, 2:5] = np.asarray(e.DECK[2:5])[None, :] - own[:, 2:5] - played.sum(1)
    pool = np.clip(pool, 0, None)
    deck = np.asarray(e.DECK, dtype=np.float64)
    held = np.empty((n, 4, 5))
    held[:, 0, :] = own
    held[:, 1:, :] = dev_counts[:, 1:, None] * e.belief_share(pool)[:, None, :]
    px[:, :, e.P_HELD:e.P_HELD + 5] = held / deck
    px[:, 0, e.P_VP] = own[:, 0] > 0
    px[:, 1:, e.P_VP] = e.p_any_vp(pool, dev_counts[:, 1:])
    g = out[:, e.XG0:e.WIDTH]
    g[:, e.G_POOL:e.G_POOL + 5] = pool / deck[None, :]
    g[:, e.G_DECK] = np.clip(25 - dev_counts.sum(1) - knights.sum(1) - played.sum((1, 2)), 0, None) / 25
    g[:, e.G_PLAYED] = np.where((c[:, 17] > 0) | (played_line.sum(1) > 0) | (knights_line > 0), 1.0, 0.0)
    bought = c[:, 12:17] + bought_line
    g[:, e.G_BOUGHT] = bought.sum(1)
    g[:, e.G_PLAYABLE:e.G_PLAYABLE + 4] = np.clip(own[:, 1:5] - bought[:, 1:5], 0, None)
    g[:, e.G_FREE] = c[:, 18] / 2
    return out.astype(np.float16)
