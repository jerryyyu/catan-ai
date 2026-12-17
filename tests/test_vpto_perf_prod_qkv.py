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
@pytest.mark.parametrize('prebuilt', [False, True])
def test_order_and_isolation(monkeypatch, tmp_path, prebuilt):
    mod = ln.kernel()
    lib = None
    if prebuilt:
        lib = tmp_path / 'qualified.so'
        lib.write_bytes(probe.build_bytes())
        if probe.sha256(lib.read_bytes()).hexdigest() != probe.PREBUILT:
            pytest.skip('unqualified toolchain')
    fast = probe.kernel(prebuilt=lib)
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
    # The parent tree lacks the offline float64 builder. Supply its
    # create_f64 bindings here while exercising both real native modules.
    def bind(self, module):
        self._native_mod = module
        self._native_engine = module.create_f64(*args)

    monkeypatch.setattr(tv.TilesValueNet, '_build_native_engine', bind)
    net = object.__new__(tv.TilesValueNet)
    net.dtype, net.dtype_name = np.float64, 'float64'
    net._native_mod, net._native_engine = mod, ctrl
    mixed = probe.compact_mixed(net)
    baseline = ln.compact_ln8(net)
    assert net._native_engine is ctrl and '_native_forward' not in vars(net)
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
            routed = mixed._native_forward(x, standardize=standardize)
            assert routed.tobytes() == baseline._native_forward(x, standardize).tobytes()
            assert np.isfinite(z).all() and y.tobytes() == z.tobytes()
    with pytest.raises(ValueError):
        fast.forward_query_f64(ctrl, x, z, False)


def test_mixed_dispatch(monkeypatch):
    from types import SimpleNamespace

    original = object()
    calls = []

    def build(net, label):
        assert net is original

        def forward(rows, standardize):
            calls.append((label, len(rows), standardize))
            return rows

        return SimpleNamespace(_native_forward=forward)

    monkeypatch.setattr(probe, 'compact_qkv', lambda net: build(net, 'qkv'))
    monkeypatch.setattr(ln, 'compact_ln8', lambda net: build(net, 'ln8'))
    local = probe.compact_mixed(original)
    for size in (1, 2, 128, 129, 1, 0):
        rows = np.empty((size, tv.WIDTH))
        for flag in (True, False):
            assert local._native_forward(rows, standardize=flag) is rows
            assert calls.pop() == ('ln8' if size == 1 else 'qkv', size, flag)
    assert not calls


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
