"""Offline only. Memoize whole, byte-identical setup calls across four rotations."""
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

_current = ContextVar('rotation_cache', default=None)


class RotationCache:
    """Limit retained input and output bytes, excluding Python container overhead."""

    def __init__(self, seed, limit=144 << 20):
        self.seed = seed
        self.limit = limit
        self.entries = {}
        self.size = self.hits = self.rows = 0

    @contextmanager
    def active(self, seed):
        if seed != self.seed or _current.get() is not None:
            raise ValueError('invalid board scope')
        snapshot = self.size, self.rows, self.hits
        self.pending = {}
        token = _current.set(self)
        try:
            yield
        except BaseException:
            self.size, self.rows, self.hits = snapshot
            raise
        else:
            self.entries.update(self.pending)
        finally:
            self.pending.clear()
            _current.reset(token)

    def evaluate(self, seat, net, rows):
        if _current.get() is not self:
            raise ValueError("inactive cache")
        # Never change the shape, ordering or chunk boundaries of a miss.
        x = np.ascontiguousarray(rows, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 1324 or net.dtype_name != 'float32':
            raise ValueError('unexpected setup input')
        key = (seat, net.meta['npz_sha256'], net._native_mod.forward_f32, x.shape, x.tobytes())
        self.rows += len(x)
        if key in self.entries:
            self.hits += len(x)
            return self.entries[key].copy()
        result = net.logits(x)
        cost = x.nbytes + result.nbytes
        if key not in self.pending and self.size + cost <= self.limit:
            self.pending[key] = result.copy()
            self.size += cost
        return result


class ReuseSetup:
    def choose(self, view, seat):
        from copy import copy
        from scripts.value_placement import SETUP
        if view.phase not in SETUP:
            return super().choose(view, seat)
        cache = _current.get()
        if cache is None or seat != view.seat:
            raise ValueError('missing rotation context or wrong seat')
        value, setup = self.net, self.setup_net

        def wrap(net):
            proxy = copy(net)
            if proxy is net:
                raise ValueError('shared network')
            proxy.logits = lambda rows: cache.evaluate(seat, net, rows)
            return proxy

        self.net, self.setup_net = wrap(value), wrap(setup)
        try:
            return super().choose(view, seat)
        finally:
            self.net, self.setup_net = value, setup
