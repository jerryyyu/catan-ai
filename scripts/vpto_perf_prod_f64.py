"""Offline opt-in for a float64 Tiles model built with #415 and Accelerate.

Use on an isolated planner before timing. The returned shallow copy shares
the immutable weights and the native workspace. Run only serial comparisons.
Never mutate a shared cached model or replace the default serving kernel.
"""
from copy import copy
from types import MethodType

import numpy as np


def _global_forward(self, rows, standardize):
    arr = np.ascontiguousarray(rows, dtype=np.float64)
    out = np.empty(len(arr), dtype=np.float64)
    forward = self._native_mod.forward_query_f64 if self._final_query_block else self._native_mod.forward_global_f64
    for start in range(0, len(arr), 128):
        chunk = slice(start, start + 128)
        forward(self._native_engine, arr[chunk], out[chunk], standardize)
    return out


def compact(net, *, query_block=False):
    """Keep 128-row boundaries. Optionally evaluate only the last block of final-layer queries."""
    from catan_ai.tiles_value import TilesValueNet

    if (type(net) is not TilesValueNet or net.dtype_name != 'float64' or net.dtype != np.float64
            or net._native_engine is None or not net._native_mod.HAS_ACCELERATE
            or not hasattr(net._native_mod, 'forward_global_f64')
            or (query_block and not hasattr(net._native_mod, 'forward_query_f64'))
            or '_native_forward' in vars(net)):
        raise ValueError('expected an unmodified float64 Accelerate TilesValueNet')
    result = copy(net)
    if result is net:
        raise RuntimeError('could not isolate model')
    result._final_query_block = query_block
    result._native_forward = MethodType(_global_forward, result)
    return result
