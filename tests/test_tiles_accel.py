"""Parity, provenance, and stale-manifest regressions for the native _tiles_accel C extension."""
import json
from pathlib import Path

import numpy as np
import pytest

from catan_ai import tiles_value as tv
from catan_ai.engine import BACKEND
from catan_ai.experiments import source_files

ROOT = Path(__file__).resolve().parent.parent


def test_source_files_tracks_tiles_accel_source_and_native_binary():
    sf = source_files()
    assert '_tiles_accel.c' in sf
    if BACKEND == 'cython':
        assert 'tiles_binary' in sf
    else:
        assert 'tiles_binary' not in sf


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_native_tiles_accel_matches_numpy_reference_across_batches_and_dtypes():
    try:
        from catan_ai import _tiles_accel
    except ImportError:
        if BACKEND == 'cython':
            pytest.fail('native Cython build must compile _tiles_accel')
        pytest.skip('optional native _tiles_accel build absent')

    data = np.load(f'{tv.TILES_V1}.npz')
    px = data['parity_x']

    for dtype, atol in (('float64', 1e-12), ('float32', 1e-5)):
        net = tv.TilesValueNet(tv.TILES_V1, dtype=dtype)
        # Force-attach the compiled C kernel directly to test both Accelerate and portable C paths.
        net._build_native_engine(mod=_tiles_accel)
        assert net._native_engine is not None
        for b in (0, 1, 5, 16, 64):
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
            if b > 0:
                assert float(np.max(np.abs(got_raw - ref))) < atol
                assert float(np.max(np.abs(got_std - ref))) < atol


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
    with pytest.raises(RuntimeError, match='missing tiles accelerator provenance'):
        tv.native_accel_binary()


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
