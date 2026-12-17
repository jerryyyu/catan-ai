"""Exact batch reuse within one immutable offline value model and seat-game."""
from copy import copy


class Batch:
    def __init__(self, net, counts, *, flexible=False):
        if net.dtype_name != 'float32' or net._native_engine is None:
            raise ValueError('requires native float32')
        self.net = net
        self.cache = {}
        self.limit = 2 * 1024 * 1024 if flexible else 512 * 1024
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
        self.cache[key] = result.copy()
        self.retained += arr.nbytes
        return result


def install(bot, counts, *, flexible=False):
    """Install last, after choosing and verifying the weights, engine and forward kernel.

    With flexible=True, any one batch may use the entire 2 MiB input
    budget. Both modes retain at most four entries in FIFO order.

    Each cache belongs to one seat in one game. Batch calls the original net
    on misses and keys only on input shape and bytes. Replacing dispatch on
    the shallow copy can therefore be ignored, and changing the original or
    its shared native module can mix old hits with new outputs.

    Keep both nets and the module (including forward_f32) immutable while
    this seat is in use. For another kernel or checkpoint, construct a fresh
    seat with its final dispatch and install a new cache before the first call.
    """
    net = copy(bot.net)
    if net is bot.net or isinstance(net.logits, Batch):
        raise ValueError('expected a fresh private dispatch')
    net.logits = Batch(bot.net, counts, flexible=flexible)
    bot.net = net
