from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.vpto_perf_repeat_batch import install

np = pytest.importorskip('numpy')


def test_exact_cache_scope():
    shared = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                             logits=lambda x: x[:, 0].copy())
    a = SimpleNamespace(net=shared)
    b = SimpleNamespace(net=shared)
    stats = Counter()
    install(a, stats)
    install(b, stats)
    data = np.array([[0., 2.], [1., 3.]], dtype='f')
    a.net.logits(data)[:] = 5
    b.net.logits(data)
    a.net.logits(data[::-1])
    a.net.logits(data.reshape(1, 4))
    a.net.logits([[-0., 2.], [1., 3.]])
    assert not stats['hits']
    assert a.net.logits(data).tobytes() == data[:, 0].tobytes()
    assert stats['hits'] == 1 and stats['saved'] == 2
    assert shared is not a.net and shared is not b.net
    for i in range(8):
        a.net.logits([[i]])
    assert len(a.net.logits.cache) == 4
    a.net.logits(data)
    assert stats['hits'] == 1
    with pytest.raises(ValueError):
        install(a, stats)


def test_input_mutation_and_returned_hits_are_isolated():
    source = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                             logits=lambda x: x[:, 0].copy())
    bot = SimpleNamespace(net=source)
    stats = Counter()
    install(bot, stats)
    x = np.array([[1., 2.]], dtype='f')
    bot.net.logits(x)
    x[0, 0] = 9
    assert bot.net.logits(x)[0] == 9
    x[0, 0] = 1
    bot.net.logits(x)[:] = 20
    assert bot.net.logits(x)[0] == 1
    assert stats['hits'] == 2
    large = np.ones((1, 131073), dtype='f')
    bot.net.logits(large)
    bot.net.logits(large)
    assert stats['hits'] == 2
    with pytest.raises(ValueError, match='float32'):
        install(SimpleNamespace(net=SimpleNamespace(dtype_name='float64', logits=None)), stats)


def test_fresh_dispatch_gets_a_fresh_cache_for_identical_inputs():
    counts = Counter()
    x = np.array([[1., 2.]], dtype='f')

    def seat(offset):
        net = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                              logits=lambda rows: rows[:, 0] + offset)
        bot = SimpleNamespace(net=net)
        install(bot, counts)
        return bot

    first = seat(0)
    assert first.net.logits(x)[0] == 1
    second = seat(10)
    assert second.net.logits(x)[0] == 11
    assert not counts['hits']
    assert first.net.logits(x)[0] == 1
    assert second.net.logits(x)[0] == 11
    assert counts['hits'] == 2


def test_flexible_input_budget_is_private_bounded_and_fifo():
    net = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                          logits=lambda rows: rows[:, 0].copy())
    bot = SimpleNamespace(net=net)
    counts = Counter()
    install(bot, counts, flexible=True)
    batch = bot.net.logits
    large = np.ones((256, 1024), dtype='f')
    batch(large)[:] = 0
    assert np.all(batch(large) == 1)
    assert counts['hits'] == 1
    batch(large * 2)
    assert batch.retained == 2 << 20
    batch([[1.]])
    batch(large * 2)
    assert counts['hits'] == 2
    batch(large)
    assert counts['hits'] == 2
    full = np.ones((512, 1024), dtype='f')
    batch(full)
    assert len(batch.cache) == 1 and batch.retained == 2 << 20
    oversized = np.ones((513, 1024), dtype='f')
    batch(oversized)
    batch(oversized)
    batch(full)
    assert counts['hits'] == 3
    for i in range(8):
        batch([[i]])
    assert len(batch.cache) == 4 and batch.retained == 16
