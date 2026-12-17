import platform

import numpy as np
import pytest

from catan_ai import tiles_value as tv
from scripts import vpto_perf_prod_ln8 as probe


def test_private_source():
    raw = probe.source()
    assert b'PyInit__ln8' in raw and b'catan_ai._ln8.EngineF64' in raw
    assert b'_tiles_accel' not in raw


@pytest.mark.skipif(platform.system() != 'Darwin' or platform.machine() != 'arm64', reason='Apple Silicon')
def test_order_and_isolation():
    mod = pytest.importorskip('catan_ai._tiles_accel')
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
    for size in (1, 8, 7, 16, 17, 127, 128, 3):
        x = rng.standard_normal((size, tv.WIDTH))
        for standardize in (True, False):
            y, z = np.empty(size), np.full(size, np.nan)
            mod.forward_query_f64(ctrl, x, y, standardize)
            fast.forward_query_f64(alt, x, z, standardize)
            assert np.isfinite(z).all() and y.tobytes() == z.tobytes()
    with pytest.raises(ValueError):
        fast.forward_query_f64(ctrl, x, z, False)


def test_bad_artifact_never_compiles(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, 'build_bytes', lambda: pytest.fail('unexpected compilation'))
    lib = tmp_path / 'probe.so'
    with pytest.raises(FileNotFoundError):
        probe.kernel(prebuilt=lib)
    lib.write_bytes(b'wrong build')
    with pytest.raises(ValueError, match='unqualified'):
        probe.kernel(prebuilt=lib)


@pytest.mark.skipif(platform.system() != 'Darwin' or platform.machine() != 'arm64', reason='Apple Silicon')
def test_prebuilt_rechecks_path(tmp_path, monkeypatch):
    lib = tmp_path / 'probe.so'
    lib.write_bytes(probe.build_bytes())
    if probe.sha256(lib.read_bytes()).hexdigest() != probe.PREBUILT:
        pytest.skip('unqualified toolchain')
    monkeypatch.setattr(probe, 'build_bytes', lambda: pytest.fail('unexpected compilation'))
    loaded = probe.kernel(prebuilt=lib)
    assert loaded.binary_sha256 == probe.PREBUILT
    assert loaded is probe.kernel(prebuilt=lib)
    lib.write_bytes(b'changed')
    with pytest.raises(ValueError, match='unqualified'):
        probe.kernel(prebuilt=lib)
