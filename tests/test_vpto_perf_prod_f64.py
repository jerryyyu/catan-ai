"""Compare both native double entry points without needing release artifacts."""
import numpy as np
import pytest

from catan_ai import tiles_value as tv


def test_compact_f64_workspace_and_bytes():
    mod = pytest.importorskip('catan_ai._tiles_accel')
    rng = np.random.default_rng(523)
    d, f = tv.D, 256

    def weights(*shape):
        return rng.normal(0, .04, shape)

    layers = [(np.ones(d), weights(d), weights(d, 3*d), weights(3*d),
               weights(d, d), weights(d), np.ones(d), weights(d),
               weights(d, f), weights(f), weights(f, d), weights(d)) for _ in range(tv.LAYERS)]
    engine = mod.create_f64(np.asarray(tv.tile_index(), dtype=np.int32), weights(tv.WIDTH),
                            rng.uniform(.5, 2, tv.WIDTH), weights(24, d),
                            weights(116, d), weights(d), weights(27, d), weights(d),
                            weights(20, d), weights(d), layers, np.ones(d), weights(d),
                            weights(d), weights(1))
    for size in (0, 1, 16, 17, 15, 32, 33, 23, 24, 25, 129, 128, 127, 3):
        x = rng.standard_normal((size, tv.WIDTH))
        for raw in (True, False):
            expected, got = np.empty(size), np.full(size, np.nan)
            mod.forward_f64(engine, x, expected, raw)
            mod.forward_global_f64(engine, x, got, raw)
            assert np.isfinite(got).all()
            assert got.tobytes() == expected.tobytes()
            got.fill(np.nan)
            mod.forward_query_f64(engine, x, got, raw)
            assert got.tobytes() == expected.tobytes(), (size, raw)
            mod.forward_f64(engine, x, got, raw)
            assert got.tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match='out must'):
        mod.forward_global_f64(engine, x, got[:-1])


def test_compact_only_changes_local_copy():
    from types import SimpleNamespace
    from scripts.vpto_perf_prod_f64 import compact

    calls = []

    def forward(engine, rows, out, raw):
        calls.append((len(rows), raw))
        assert rows.dtype == np.float64 and rows.flags.c_contiguous
        out[:] = rows[:, 0]

    net = object.__new__(tv.TilesValueNet)
    net.dtype_name, net.dtype = 'float64', np.float64
    net._native_engine = object()
    net._native_mod = SimpleNamespace(HAS_ACCELERATE=True, forward_global_f64=forward)
    local = compact(net)
    x = np.arange(257 * 4, dtype=np.float32).reshape(257, 4)[:, ::2]
    assert np.array_equal(local._native_forward(x, False), x[:, 0])
    assert calls == [(128, False), (128, False), (1, False)]
    assert '_native_forward' not in vars(net)
    with pytest.raises(ValueError):
        compact(local)
    with pytest.raises(ValueError):
        compact(net, query_block=True)

    def query(engine, rows, out, raw):
        forward(engine, rows, out, raw)
        out[:] += 1.

    net._native_mod.forward_query_f64 = query
    calls.clear()
    narrowed = compact(net, query_block=True)
    assert np.array_equal(narrowed._native_forward(x, True), x[:, 0] + 1.)
    assert calls == [(128, True), (128, True), (1, True)]
    assert np.array_equal(local._native_forward(x, False), x[:, 0])
    assert '_final_query_block' not in vars(net)
    net.dtype_name = 'float32'
    with pytest.raises(ValueError):
        compact(net)
