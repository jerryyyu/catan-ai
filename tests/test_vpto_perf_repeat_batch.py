from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.vpto_perf_repeat_batch import install

np = pytest.importorskip('numpy')


@pytest.mark.parametrize('flexible', [False, True])
def test_exact_cache_scope(flexible):
    shared = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                             logits=lambda x: x[:, 0].copy())
    a = SimpleNamespace(net=shared)
    b = SimpleNamespace(net=shared)
    stats = Counter()
    install(a, stats, flexible=flexible)
    install(b, stats, flexible=flexible)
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
        install(a, stats, flexible=flexible)


@pytest.mark.parametrize('flexible', [False, True])
def test_input_mutation_and_returned_hits_are_isolated(flexible):
    source = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                             logits=lambda x: x[:, 0].copy())
    bot = SimpleNamespace(net=source)
    stats = Counter()
    install(bot, stats, flexible=flexible)
    x = np.array([[1., 2.]], dtype='f')
    bot.net.logits(x)
    x[0, 0] = 9
    assert bot.net.logits(x)[0] == 9
    x[0, 0] = 1
    bot.net.logits(x)[:] = 20
    assert bot.net.logits(x)[0] == 1
    assert stats['hits'] == 2
    large = np.ones((1, (524288 if flexible else 131072) + 1), dtype='f')
    bot.net.logits(large)
    bot.net.logits(large)
    assert stats['hits'] == 2
    with pytest.raises(ValueError, match='float32'):
        install(SimpleNamespace(net=SimpleNamespace(dtype_name='float64', logits=None)), stats)


def test_flexible_budget_reuses_large_batches_and_evicts_by_bytes():
    source = SimpleNamespace(dtype_name='float32', dtype=np.float32, np=np, _native_engine=object(),
                             logits=lambda x: x[:, 0].copy())
    bot = SimpleNamespace(net=source)
    stats = Counter()
    install(bot, stats, flexible=True)
    predict = bot.net.logits
    # 100 t15c rows (529,600 bytes) exceed the old per-entry bound.
    rows = np.ones((100, 1324), dtype='f')
    predict(rows)[:] = 0
    assert predict(rows).all() and stats['hits'] == 1
    predict(rows * 2)
    predict(rows * 3)
    assert len(predict.cache) == 3
    # 256 rows need two evictions, leaving only the newest small entry.
    predict(np.ones((256, 1324), dtype='f'))
    assert len(predict.cache) == 2 and predict.retained == 356 * 1324 * 4
    predict(rows * 3)
    assert stats['hits'] == 2
    predict(rows)
    assert stats['hits'] == 2
    for n in (512, 513):
        full = np.ones((n, 1024), dtype='f')
        predict(full)
        predict(full)
        assert predict.retained == 2 * 1024 * 1024 and len(predict.cache) == 1
    assert stats['hits'] == 3
