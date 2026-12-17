"""Offline R19 experiment, one fresh memo per seat and game. No service defaults."""
from collections import OrderedDict
from copy import copy

import numpy as np

from scripts.value_swap_seat import _v3


class _BatchMemo:
    """Keep complete inputs including seat-relative context, never share across seats.

    Restrict to contiguous float64 matrices and preserve row order and batch
    shape. No row compaction or changed BLAS shapes. Each returned vector is
    independent of saved values. The caller owns a fixed read-only model.
    """

    def __init__(self, net):
        self.score = net.logits
        self.width = len(net.mean)
        self.entries = OrderedDict()
        self.hits = self.saved_rows = self.calls = self.rows = 0

    def __call__(self, rows):
        if (type(rows) is not np.ndarray or rows.dtype != np.float64 or rows.ndim != 2
                or rows.shape[1] != self.width or not rows.flags.c_contiguous
                or not rows.flags.aligned or not 0 < len(rows) <= 128):
            return self.score(rows)
        self.calls += 1
        self.rows += len(rows)
        # Width and dtype are fixed, so byte length also determines row count.
        key = rows.tobytes()
        result = self.entries.get(key)
        if result is not None:
            self.hits += 1
            self.saved_rows += len(rows)
            self.entries.move_to_end(key)
            return result.copy()
        result = self.score(rows)
        self.entries[key] = result.copy()
        if len(self.entries) > 8:
            self.entries.popitem(last=False)
        return result


def memoized_value(net):
    """Return a private dispatch copy of a pristine v3 serving model for serial use."""
    if (type(net) is not _v3().TilesValueNetV3 or net.dtype_name != 'float64'
            or net._native_engine is not None or 'logits' in vars(net)
            or '_numpy_forward_standardized' in vars(net)):
        raise ValueError('expected the original float64 NumPy v3 network')
    result = copy(net)
    result.logits = _BatchMemo(net)
    return result
