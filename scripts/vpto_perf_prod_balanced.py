"""Offline Apple Silicon latency experiment for a private #556 value net.

Small DGEMMs can give different score bytes. Preserve the reference 128-row
boundaries, and never introduce one- or two-row calls. This is empirical:
check exact parity on the target host and weights before timing.
"""
from types import MethodType

import numpy as np

from scripts.vpto_perf_prod_ln8 import compact_ln8


def chunks(n):
    for base in range(0, n, 128):
        start = base
        end = min(base + 128, n)
        while end - start > 32:
            step = 24 if end - start in (33, 34) else 32
            yield slice(start, start + step)
            start += step
        yield slice(start, end)


def _balanced(self, rows, standardize):
    arr = np.ascontiguousarray(rows, dtype=np.float64)
    out = np.empty(len(arr), dtype=np.float64)
    forward = self._native_mod.forward_query_f64
    for part in chunks(len(arr)):
        forward(self._native_engine, arr[part], out[part], standardize)
    return out


def balanced_value(net, *, verify=False):
    """Return an isolated model. In verify mode compare every score to LN8."""
    local = compact_ln8(net)
    reference = local._native_forward
    fast = MethodType(_balanced, local)

    def checked(rows, standardize):
        actual = fast(rows, standardize)
        expected = reference(rows, standardize)
        if actual.tobytes() != expected.tobytes():
            raise ValueError('balanced float64 score mismatch')
        return actual

    local._native_forward = checked if verify else fast
    return local
