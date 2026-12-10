"""Parity, provenance, and stale-manifest regressions for the native _tiles_accel C extension."""
import json
from pathlib import Path

import numpy as np
import pytest

from catan_ai import tiles_value as tv
from catan_ai.engine import BACKEND
from catan_ai.experiments import source_files
from catan_ai.parameter_planner import DEFAULT, load_parameters

ROOT = Path(__file__).resolve().parent.parent


def test_tiles_provenance_does_not_change_economic_checkpoint_binding(tmp_path, monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    sf = source_files()
    assert '_tiles_accel.c' in sf
    assert 'tiles_binary' not in sf
    checkpoint = tmp_path / 'economic.json'
    checkpoint.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': sf}))
    before = load_parameters(checkpoint)
    if BACKEND == 'cython':
        mod = tv._verify_native_accel()
        if mod.HAS_ACCELERATE:
            monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
            assert 'tiles_binary' in source_files()
            assert source_files(include_tiles_binary=False) == sf
            assert load_parameters(checkpoint) == before
            monkeypatch.delenv('CATAN_TILES_ACCEL')
            assert load_parameters(checkpoint) == before


def test_float32_tiles_accel_matches_numpy_and_float64_stays_exact(monkeypatch):
    try:
        from catan_ai import _tiles_accel
    except ImportError:
        if BACKEND == 'cython':
            pytest.fail('native Cython build must compile _tiles_accel')
        pytest.skip('optional native _tiles_accel build absent')

    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    rng = np.random.default_rng(193)
    d, ffn = tv.D, 256
    shapes = {'tile': (d, 116), 'player': (d, 27), 'glob': (d, 20), 'head': (1, d), 'norm': (d,)}
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}.'
        shapes.update({p + k: s for k, s in {
            'norm1': (d,), 'norm2': (d,), 'self_attn.in_proj': (3*d, d),
            'self_attn.out_proj': (d, d), 'linear1': (ffn, d), 'linear2': (d, ffn),
        }.items()})
    w = {}
    for key, shape in shapes.items():
        sep = '_' if key.endswith('in_proj') else '.'
        w[key + sep + 'weight'] = rng.normal(1 if len(shape) == 1 else 0, .04, shape)
        w[key + sep + 'bias'] = rng.normal(0, .02, shape[0])
    px = rng.normal(size=(64, tv.WIDTH))

    for dtype, atol in (('float64', 1e-12), ('float32', 1e-5)):
        net = tv.TilesValueNet.from_arrays(
            w, np.zeros(tv.WIDTH), np.ones(tv.WIDTH), tv.tile_index(), np.zeros((24, d)), dtype=dtype,
        )
        # Use the compiled module even on hosts with only the portable C implementation.
        monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
        monkeypatch.setattr(tv, '_active_native_accel', lambda: _tiles_accel)
        net._build_native_engine()
        assert (net._native_engine is not None) == (dtype == 'float32')
        for b in (0, 1, 5, 16, 64, 257):
            if b == 0:
                rows = np.zeros((0, tv.WIDTH), dtype=net.dtype)
            else:
                reps = (b + len(px) - 1) // len(px)
                rows = np.tile(px, (reps, 1))[:b]
            got_raw = net.logits(rows)
            x_std = net.standardize(rows)
            got_std = net.forward_standardized(x_std)
            ref = net._numpy_forward_standardized(x_std)
            assert got_raw.dtype == net.dtype
            assert got_std.dtype == net.dtype
            assert got_raw.shape == (b,)
            assert got_std.shape == (b,)
            if dtype == 'float64':
                np.testing.assert_array_equal(got_raw, ref)
                np.testing.assert_array_equal(got_std, ref)
            elif b:
                np.testing.assert_allclose(got_raw, ref, rtol=0, atol=atol)
                np.testing.assert_allclose(got_std, ref, rtol=0, atol=atol)
        monkeypatch.delenv('CATAN_TILES_ACCEL')
        monkeypatch.setattr(tv, '_active_native_accel', lambda: None)


def test_python_backend_keeps_pure_numpy_path():
    if BACKEND != 'python':
        pytest.skip('pure-Python backend check only')
    assert tv.native_accel_binary() is None
    assert tv._active_native_accel() is None


def test_cython_backend_rejects_stale_tiles_accel_manifest(tmp_path, monkeypatch):
    if BACKEND != 'cython':
        pytest.skip('Cython backend check only')
    manifest = Path(tv.__file__).parent / '_native_manifest.json'
    orig = json.loads(manifest.read_text())
    stale = tmp_path / '_native_manifest.json'
    stale.write_text(json.dumps({**orig, 'tiles_source_sha256': '0' * 64}))
    orig_read = Path.read_text

    def fake_read(self, *args, **kwargs):
        if self == manifest:
            return stale.read_text()
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', fake_read)
    with pytest.raises(RuntimeError, match='stale'):
        tv._verify_native_accel()


def test_cython_backend_rejects_legacy_manifest_without_tiles_entry(tmp_path, monkeypatch):
    if BACKEND != 'cython':
        pytest.skip('Cython backend check only')
    manifest = Path(tv.__file__).parent / '_native_manifest.json'
    orig = json.loads(manifest.read_text())
    legacy = {k: v for k, v in orig.items() if not k.startswith('tiles_')}
    legacy_path = tmp_path / '_native_manifest.json'
    legacy_path.write_text(json.dumps(legacy))
    orig_read = Path.read_text

    def fake_read(self, *args, **kwargs):
        if self == manifest:
            return legacy_path.read_text()
        return orig_read(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', fake_read)
    with pytest.raises(RuntimeError, match='missing tiles accelerator provenance'):
        tv._verify_native_accel()
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    assert tv.native_accel_binary() is None
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setenv('CATAN_ENGINE', 'cython')
    with pytest.raises(RuntimeError, match='missing tiles accelerator provenance'):
        tv.native_accel_binary()
    monkeypatch.setenv('CATAN_ENGINE', 'auto')
    assert tv.native_accel_binary() is None


@pytest.mark.skipif(BACKEND != 'cython', reason='Cython backend check only')
@pytest.mark.parametrize(('field', 'value', 'message'), [
    ('tiles_binary', 'absent-tiles-accelerator.so', 'path differs from manifest'),
    ('tiles_binary', '../outside.so', 'invalid tiles accelerator binary filename'),
    ('tiles_binary_sha256', '0' * 64, 'binary differs from manifest'),
])
def test_cython_backend_rejects_invalid_binary_before_import(monkeypatch, field, value, message):
    manifest = Path(tv.__file__).resolve().parent / '_native_manifest.json'
    modified = {**json.loads(manifest.read_text()), field: value}
    read_text = Path.read_text

    def fake_read(path, *args, **kwargs):
        if path == manifest:
            return json.dumps(modified)
        return read_text(path, *args, **kwargs)

    def unexpected_import(name):
        pytest.fail(f'{name} imported before verification')

    monkeypatch.setattr(Path, 'read_text', fake_read)
    monkeypatch.setattr(tv, 'import_module', unexpected_import)
    with pytest.raises(RuntimeError, match=message):
        tv._verify_native_accel()
