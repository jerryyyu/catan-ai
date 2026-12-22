"""Parity and provenance of the encoder-v3 native kernel (scripts/_tiles_accel_v3.c -> catan_ai._tiles_accel_v3).

float64 stays NumPy (bit-exact to the reference forward); float32 runs the kernel within the v2 kernel's tolerance
(1e-5 of float32 NumPy, tests/test_tiles_accel.py) and within the export parity bar (1e-4) of float64 and torch.
On encoder v2's token layout the v3 kernel reproduces the v2 kernel bit for bit, and the v2 kernel itself is
unchanged (same source, same outputs). Kernel cases skip without a native build; under CATAN_ENGINE=cython a
missing kernel fails.
"""
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')

from catan_ai import tiles_value as tv  # noqa: E402
from catan_ai.engine import BACKEND  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import encoding_v3 as e3  # noqa: E402
import tiles_value_v3 as t3  # noqa: E402

V2_TOKENS = (tv.tile_index(), [list(range(tv.P0 + k * tv.PLAYER_W, tv.P0 + (k + 1) * tv.PLAYER_W)) for k in range(4)],
             list(range(tv.G0, tv.WIDTH)))
TYPES = np.asarray([0] * 19 + [1] * 4 + [2])


def _kernel(name):
    try:
        return __import__(f'catan_ai.{name}', fromlist=[name])
    except ImportError:
        if BACKEND == 'cython':
            pytest.fail(f'native Cython build must compile {name}')
        pytest.skip(f'optional native {name} build absent')


def _weights(rng, tw, pw, gw, d=tv.D):
    shapes = {'tile': (d, tw), 'player': (d, pw), 'glob': (d, gw), 'head': (1, d), 'norm': (d,)}
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}.'
        shapes.update({p + k: s for k, s in {'norm1': (d,), 'norm2': (d,), 'self_attn.in_proj': (3 * d, d),
                                             'self_attn.out_proj': (d, d), 'linear1': (256, d),
                                             'linear2': (d, 256)}.items()})
    w = {}
    for key, shape in shapes.items():
        sep = '_' if key.endswith('in_proj') else '.'
        w[key + sep + 'weight'] = rng.normal(1 if len(shape) == 1 else 0, .04, shape)
        w[key + sep + 'bias'] = rng.normal(0, .02, shape[0])
    w['pos'], w['kind'] = rng.normal(0, .02, (24, d)), rng.normal(0, .02, (3, d))
    return w


def _v3_net(seed=193):
    rng = np.random.default_rng(seed)
    tiles, players, glob = e3.token_index()
    w = _weights(rng, len(tiles[0]), len(players[0]), len(glob))
    mean, sd = rng.normal(0, .3, e3.WIDTH), rng.uniform(.5, 2, e3.WIDTH)
    rows = mean + sd * rng.normal(size=(64, e3.WIDTH))
    return w, mean, sd, rows


def _batches(px):
    for b in (0, 1, 5, 16, 64, 257):
        yield np.tile(px, ((b + len(px) - 1) // len(px) or 1, 1))[:b]


def test_v3_kernel_float32_matches_numpy_and_float64_stays_numpy_exact(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)     # the NumPy default holds even when the shell exports it
    kernel = _kernel('_tiles_accel_v3')
    w, mean, sd, px = _v3_net()
    ref64 = t3.TilesValueNetV3.from_arrays(w, mean, sd)
    for dtype in ('float64', 'float32'):
        net = t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype=dtype)
        assert net._native_engine is None                       # nothing active without CATAN_TILES_ACCEL=1
        net._build_native_engine(kernel)
        assert (net._native_engine is not None) == (dtype == 'float32')
        if dtype == 'float32':
            assert kernel.layout(net._native_engine) == (e3.WIDTH, 158, 9 + 27, 61)
        for rows in _batches(px):
            rows = rows.astype(net.dtype)
            x_std = net.standardize(rows)
            ref = net._numpy_forward_standardized(x_std)
            got_raw, got_std = net.logits(rows), net.forward_standardized(x_std)
            assert got_raw.dtype == got_std.dtype == net.dtype and got_raw.shape == got_std.shape == (len(rows),)
            if dtype == 'float64':
                np.testing.assert_array_equal(got_raw, ref)
                np.testing.assert_array_equal(got_std, ref)
            elif len(rows):
                np.testing.assert_allclose(got_raw, ref, rtol=0, atol=1e-5)
                np.testing.assert_allclose(got_std, ref, rtol=0, atol=1e-5)
                np.testing.assert_allclose(got_raw, ref64.logits(rows.astype(np.float64)), rtol=0, atol=tv.PARITY_ATOL)


def test_v3_kernel_on_the_v2_layout_is_the_v2_kernel_bit_for_bit():
    v2k, v3k = _kernel('_tiles_accel'), _kernel('_tiles_accel_v3')
    rng = np.random.default_rng(11)
    w = _weights(rng, 116, 27, 20)
    mean, sd = rng.normal(0, .3, tv.WIDTH), rng.uniform(.5, 2, tv.WIDTH)
    rows = (mean + sd * rng.normal(size=(200, tv.WIDTH))).astype(np.float32)
    embed = w['pos'] + w['kind'][TYPES]
    v2 = tv.TilesValueNet.from_arrays({k: v for k, v in w.items() if k not in ('pos', 'kind')}, mean, sd,
                                      tv.tile_index(), embed, dtype='float32')
    v2._build_native_engine(v2k)
    via3 = t3.TilesValueNetV3.from_arrays(w, mean, sd, embed=embed, dtype='float32', tokens=V2_TOKENS)
    via3._build_native_engine(v3k)
    assert v3k.layout(via3._native_engine) == (tv.WIDTH, 116, 27, 20)
    np.testing.assert_array_equal(via3.logits(rows), v2.logits(rows))
    np.testing.assert_array_equal(via3.forward_standardized(v2.standardize(rows)),
                                  v2.forward_standardized(v2.standardize(rows)))


def test_v3_kernel_matches_torch():
    torch = pytest.importorskip('torch')
    kernel = _kernel('_tiles_accel_v3')
    import tiles_v3
    torch.manual_seed(5)
    net = tiles_v3.make_net_v3(torch).eval().double()
    w = {k: v.detach().numpy() for k, v in net.state_dict().items() if k not in ('tidx', 'pidx', 'gidx', 'types')}
    _, mean, sd, rows = _v3_net(7)
    with torch.no_grad():
        ref = net((torch.from_numpy(rows) - torch.from_numpy(mean)) / torch.from_numpy(sd)).numpy()
    np.testing.assert_allclose(t3.TilesValueNetV3.from_arrays(w, mean, sd).logits(rows), ref, rtol=0, atol=1e-10)
    f32 = t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype='float32')
    f32._build_native_engine(kernel)
    assert f32._native_engine is not None
    np.testing.assert_allclose(f32.logits(rows), ref, rtol=0, atol=tv.PARITY_ATOL)


def test_kernel_refuses_bad_layouts_and_row_widths():
    kernel = _kernel('_tiles_accel_v3')
    w, mean, sd, rows = _v3_net()
    net = t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype='float32')
    net._build_native_engine(kernel)
    out = np.empty(2, dtype=np.float32)
    with pytest.raises(ValueError, match='shape'):
        kernel.forward_f32(net._native_engine, np.zeros((2, e3.WIDTH - 1), dtype=np.float32), out, True)
    bad = t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype='float32')
    bad.gidx = bad.gidx.copy()
    bad.gidx[0] = e3.WIDTH
    with pytest.raises(ValueError, match='gidx index out of range'):
        bad._build_native_engine(kernel)


def test_serving_net_reports_the_kernel_the_v3_net_runs(monkeypatch):
    from catan_ai.arena_tiles import ACCEL_IDENTITY, identity
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)     # the NumPy default holds even when the shell exports it
    kernel = _kernel('_tiles_accel_v3')
    w, mean, sd, _ = _v3_net()
    inner = t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype='float32')
    serving = t3.V3ServingNet(inner)

    class Bot:
        net = serving
        setup_net = inner
    assert identity(Bot())['tiles_kernel'] == 'numpy'
    inner._build_native_engine(kernel)
    assert identity(Bot()) == ACCEL_IDENTITY


def test_python_backend_never_activates_the_v3_kernel(monkeypatch):
    if BACKEND != 'python':
        pytest.skip('pure-Python backend check only')
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    assert t3.verify_native_accel_v3() is None and t3.native_accel_binary_v3() is None


def _manifest_override(monkeypatch, tmp_path, edit):
    import catan_ai
    manifest = Path(catan_ai.__file__).resolve().parent / '_native_manifest.json'
    fake = tmp_path / 'manifest.json'
    fake.write_text(json.dumps(edit(json.loads(manifest.read_text()))))
    real = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda self, *a, **k: real(fake if self == manifest else self, *a, **k))


def test_cython_backend_verifies_the_v3_kernel_and_refuses_stale_or_missing_provenance(tmp_path, monkeypatch):
    if BACKEND != 'cython':
        pytest.skip('Cython backend check only')
    mod = t3.verify_native_accel_v3()
    assert mod is not None and Path(mod.__file__).name.startswith('_tiles_accel_v3')
    _manifest_override(monkeypatch, tmp_path, lambda m: {**m, 'tiles_v3_source_sha256': '0' * 64})
    with pytest.raises(RuntimeError, match='stale'):
        t3.verify_native_accel_v3()
    _manifest_override(monkeypatch, tmp_path, lambda m: {k: v for k, v in m.items() if not k.startswith('tiles_v3_')})
    with pytest.raises(RuntimeError, match='missing v3 tiles accelerator provenance'):
        t3.verify_native_accel_v3()
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    assert t3.native_accel_binary_v3() is None                 # not requested: never verified, never active
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setenv('CATAN_ENGINE', 'cython')
    with pytest.raises(RuntimeError):
        t3.native_accel_binary_v3()                            # requested: fails closed


def test_v2_kernel_source_is_untouched():
    """The v2 kernel and its serving module keep the hashes the served economic checkpoint binds."""
    import hashlib
    pins = json.loads((ROOT / 'checkpoints' / 'planner_parameter.json').read_text())['source']
    for name in ('_tiles_accel.c', 'tiles_value.py'):
        assert hashlib.sha256((ROOT / 'src' / 'catan_ai' / name).read_bytes()).hexdigest() == pins[name]


# ------------------------------------------------------------------------------------------------ constant inputs
def _phase_net(dtype='float64'):
    """A net trained, like every pinned v3 export, on end-of-turn rows only: rolled, free roads, phase and offer constant."""
    w, mean, sd, _ = _v3_net()
    fixed = [e3.XG0 + e3.G_ROLLED, *range(e3.XG0 + e3.G_PHASE, e3.WIDTH)]
    mean[fixed], sd[fixed] = 0, 1e-6
    mean[[e3.XG0 + e3.G_ROLLED, e3.XG0 + e3.G_PHASE + e3.PHASES.index('actions')]] = 1
    return t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype=dtype)


@pytest.mark.parametrize('dtype', ['float64', 'float32'])
def test_rows_that_are_not_end_of_turn_are_refused(dtype):
    from dataclasses import replace
    net = _phase_net(dtype)
    if dtype == 'float32':
        net._build_native_engine(_kernel('_tiles_accel_v3'))
        assert net._native_engine is not None
    end = e3.Context(played=((0, 0, 0),) * 4, phase='actions', rolled=True, played_development=False, free_roads=0,
                     offer=None, pending_vertex=None, bought=(0,) * 5)
    v2 = np.random.default_rng(5).uniform(0, 1, (3, e3.V2_WIDTH))
    good = e3.extend(v2, end).astype(dtype)
    assert np.isfinite(net.logits(good)).all() and len(net.logits(good[:0])) == 0
    offer = (0, 1, (1, 0, 0, 0, 0), (0, 1, 0, 0, 0))
    wrong = [{'phase': p} for p in e3.PHASES if p != 'actions']
    for change in (*wrong, {'rolled': False}, {'free_roads': 1}, {'offer': offer}):
        row = e3.extend(v2[:1], replace(end, **{'pending_vertex': 0, **change})).astype(dtype)
        with pytest.raises(ValueError, match='end-of-turn rows only'):
            net.logits(np.concatenate([good, row]))   # one bad row refuses its batch


def test_a_net_trained_on_varying_phases_is_not_restricted():
    w, mean, sd, rows = _v3_net()
    net = t3.TilesValueNetV3.from_arrays(w, mean, sd)
    assert len(net._fixed) == 0 and np.isfinite(net.logits(rows)).all()


@pytest.mark.parametrize('stem', ['value-t16v3', 'value-c01vm', 'value-c02v'])
def test_pinned_exports_restrict_exactly_the_end_of_turn_inputs(stem):
    path = ROOT / 'checkpoints' / stem
    if not path.with_name(f'{stem}.npz').exists():
        pytest.skip(f'needs local {stem}.npz')
    net = t3.load_tiles_value_net_v3(path)
    end_turn = _phase_net()
    assert net._fixed.tolist() == end_turn._fixed.tolist()
    assert net._fixed_values.tolist() == end_turn._fixed_values.tolist()
