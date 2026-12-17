import platform

import numpy as np
import pytest

from catan_ai import tiles_value as tv
from scripts import vpto_perf_prod_ln8 as ln
from scripts import vpto_perf_prod_qkv as probe


def test_private_source():
    raw = probe.source()
    assert b'PyInit__qkv3' in raw and b'catan_ai._qkv3.EngineF64' in raw
    assert b'_tiles_accel' not in raw


@pytest.mark.skipif(platform.system() != 'Darwin' or platform.machine() != 'arm64', reason='Apple Silicon')
def test_order_and_isolation():
    mod = ln.kernel()
    fast = probe.kernel()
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
    ctrl, alt = mod.create_f64(*args), fast.create_f64(*args)
    for size in (1, 8, 7, 16, 17, 127, 128, 129, 3):
        x = rng.standard_normal((size, tv.WIDTH))
        if size > 2:
            x[1::3] = x[::3][:len(x[1::3])]
            x[2::3] = x[1::3][:len(x[2::3])]
            x[2::3, 0] += 1
        for standardize in (True, False):
            y, z = np.empty(size), np.full(size, np.nan)
            mod.forward_query_f64(ctrl, x, y, standardize)
            fast.forward_query_f64(alt, x, z, standardize)
            assert np.isfinite(z).all() and y.tobytes() == z.tobytes()
    with pytest.raises(ValueError):
        fast.forward_query_f64(ctrl, x, z, False)
