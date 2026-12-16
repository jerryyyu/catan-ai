"""Exact batch reuse within one immutable offline value model and seat-game."""
from copy import copy


class Batch:
    def __init__(self, net, counts, *, flexible=False):
        if net.dtype_name != 'float32' or net._native_engine is None:
            raise ValueError('requires native float32')
        self.net = net
        self.cache = {}
        # Same 2 MiB of retained input per seat. Default preserves #512.
        self.limit = (2048 if flexible else 512) * 1024
        self.retained = 0
        self.counts = counts

    def __call__(self, rows):
        arr = self.net.np.ascontiguousarray(rows, dtype=self.net.dtype)
        self.counts['calls'] += 1
        self.counts['rows'] += len(arr)
        if not 0 < arr.nbytes <= self.limit:
            return self.net.logits(arr)
        key = arr.shape, arr.tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            self.counts['hits'] += 1
            self.counts['saved'] += len(arr)
            return hit.copy()
        result = self.net.logits(arr)
        while len(self.cache) >= 4 or self.retained + arr.nbytes > 2 * 1024 * 1024:
            oldest = next(iter(self.cache))
            self.retained -= len(oldest[1])
            del self.cache[oldest]
        self.retained += arr.nbytes
        self.cache[key] = result.copy()
        return result


def install(bot, counts, *, flexible=False):
    net = copy(bot.net)
    if net is bot.net or isinstance(net.logits, Batch):
        raise ValueError('expected a fresh private dispatch')
    net.logits = Batch(bot.net, counts, flexible=flexible)
    bot.net = net
