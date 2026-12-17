"""Opt-in bounded native reconstruction of stored end-turn rows. No serving hooks."""
import ctypes
from operator import index

import numpy as np

from tools.openhex import v3_accel as native


def extend_columns(x, ctx, *, build_dir=native.ROOT / 'runs/v3-end-turn-batch', chunk=256):
    """Expand stored float16 end-turn rows with their own public context.

    One native call per bounded slice regardless of context diversity. Keep
    the reference double arithmetic and cast directly to half on storage.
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
    lib, _ = native.load_library(build_dir)
    extend = lib.v3_end_turn_rows
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    extend.argtypes = [ptr, integer, ptr, ptr, ptr, ptr, ptr, ptr, integer, ptr]
    extend.restype = None
    topology = native._topology()
    phase = native.PHASES.index('actions')
    scratch = np.empty((min(chunk, len(x)), native.WIDTH), np.float64)
    for start in range(0, len(x), chunk):
        rows = np.ascontiguousarray(x[start:start + chunk], dtype=np.float64)
        contexts = np.ascontiguousarray(ctx[start:start + chunk])
        extend(rows.ctypes.data, len(rows), contexts.ctypes.data,
               *(a.ctypes.data for a in topology), phase, scratch.ctypes.data)
        out[start:start + chunk] = scratch[:len(rows)]
    return out
