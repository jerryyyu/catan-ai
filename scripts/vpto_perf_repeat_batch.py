"""Exact batch reuse within one immutable offline value model and seat-game."""
from copy import copy


class Batch:
    def __init__(self, net, counts):
        if net.dtype_name != 'float32' or net._native_engine is None:
            raise ValueError('requires native float32')
        self.net = net
        self.cache = {}
        self.counts = counts

    def __call__(self, rows):
        arr = self.net.np.ascontiguousarray(rows, dtype=self.net.dtype)
        self.counts['calls'] += 1
        self.counts['rows'] += len(arr)
        if not 0 < arr.nbytes <= 512 * 1024:
            return self.net.logits(arr)
        key = arr.shape, arr.tobytes()
        hit = self.cache.get(key)
        if hit is not None:
            self.counts['hits'] += 1
            self.counts['saved'] += len(arr)
            return hit.copy()
        result = self.net.logits(arr)
        if len(self.cache) >= 4:
            del self.cache[next(iter(self.cache))]
        self.cache[key] = result.copy()
        return result


def install(bot, counts):
    """Install last, after choosing and verifying the weights, engine and forward kernel.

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
    net.logits = Batch(bot.net, counts)
    bot.net = net
