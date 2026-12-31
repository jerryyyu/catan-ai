"""Parity, provenance, and stale-manifest regressions for the native _tiles_accel C extension."""
import json
from pathlib import Path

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
