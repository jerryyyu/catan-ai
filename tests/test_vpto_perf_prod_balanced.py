import platform
from types import SimpleNamespace

import numpy as np
import pytest

from catan_ai import tiles_value as tv
from scripts import vpto_perf_prod_balanced as probe


def test_tail_boundaries():
    for n in range(514):
        parts = list(probe.chunks(n))
        assert [i for s in parts for i in range(s.start, s.stop)] == list(range(n))
        for s in parts:
            assert 1 <= s.stop - s.start <= 32
            assert s.start // 128 == (s.stop - 1) // 128
            if s.stop - s.start < 3:
                assert s.start % 128 == 0 and s.stop == n


def test_verify_rejects_drift(monkeypatch):
    def write(engine, x, out, standardize):
        out[:] = -0.0
    fake = SimpleNamespace(_native_mod=SimpleNamespace(forward_query_f64=write),
                           _native_engine=None, _native_forward=lambda x, s: np.zeros(len(x)))
    monkeypatch.setattr(probe, 'compact_ln8', lambda net: fake)
    with pytest.raises(ValueError, match='score mismatch'):
        probe.balanced_value(None, verify=True)._native_forward(np.zeros((33, tv.WIDTH)), True)


@pytest.mark.skipif(platform.system() != 'Darwin' or platform.machine() != 'arm64', reason='Apple Silicon')
def test_native_parity():
    from scripts.vpto_perf_prod_ln8 import kernel
    fast = kernel()
    rng = np.random.default_rng(523)
    d, f = tv.D, 256

    def weights(*shape):
        return rng.normal(0, .04, shape)

    layers = [(np.ones(d), weights(d), weights(d, 3*d), weights(3*d),
               weights(d, d), weights(d), np.ones(d), weights(d),
               weights(d, f), weights(f), weights(f, d), weights(d)) for _ in range(tv.LAYERS)]
    args = (np.asarray(tv.tile_index(), dtype=np.int32), weights(tv.WIDTH),
            rng.uniform(.5, 2, tv.WIDTH), weights(24, d),
            weights(116, d), weights(d), weights(27, d), weights(d),
            weights(20, d), weights(d), layers, np.ones(d), weights(d),
            weights(d), weights(1))
    net = SimpleNamespace(_native_mod=fast, _native_engine=fast.create_f64(*args))
    x = rng.standard_normal((258, tv.WIDTH))
    for n in (1, 2, 31, 32, 33, 34, 35, 50, 65, 66, 97, 98, 127, 128, 129, 130, 185, 258):
        for standardize in (True, False):
            expected = np.empty(n)
            for start in range(0, n, 128):
                part = slice(start, min(n, start + 128))
                fast.forward_query_f64(net._native_engine, x[part], expected[part], standardize)
            y = probe._balanced(net, x[:n], standardize)
            assert np.isfinite(y).all() and expected.tobytes() == y.tobytes()
