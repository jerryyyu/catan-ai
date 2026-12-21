"""Exercise the producer's configuration, trace reference and worker path without a native build."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
import onpolicy_rows as op  # noqa: E402

DECL = ROOT / 'experiments/value-data-r20-500k.json'


def test_record_rows_config(tmp_path):
    assert 'record_rows' not in op.load_config(DECL, host='mini')
    p = tmp_path / 'new.json'
    base = json.loads(DECL.read_text())
    for change in ({'producer': op.NATIVE_PRODUCER}, {'record_rows': op.NATIVE_ROWS[0]}):
        p.write_text(json.dumps({**base, **change}))
        with pytest.raises(op.Refused, match='declaration'):
            op.load_config(p, host='mini')
    raw = {**base, 'producer': op.NATIVE_PRODUCER, 'record_rows': op.NATIVE_ROWS[0]}
    p.write_text(json.dumps(raw))
    assert op.load_config(p, host='mini')['record_rows'] == op.NATIVE_ROWS[0]
    for name in ('r19_record', 'r20'):
        with pytest.raises(op.Refused, match='record_rows'):
            op.load_config(p, smoke_seat=name, host='mini')
    for change in ({'record_rows': None}, {'record_rows': True}, {'record_rows': 'other'},
                   {'perf': {}}, {'tiles_accel': False}, {'tiles_dtype': 'float64'}):
        p.write_text(json.dumps({**raw, **change}))
        with pytest.raises(op.Refused, match='record_rows'):
            op.load_config(p, host='mini')


@pytest.mark.parametrize('mode', op.NATIVE_ROWS)
def test_trace_and_worker(monkeypatch, mode):
    from catan_ai import arena_tiles as tiles
    from scripts import openhex_arena, vpto_perf_native_record as native
    from scripts import vpto_perf_record_priors as rp, vpto_perf_view_context as vc

    stem = 'checkpoints/value-c01vm'
    seen = []
    tags = {'offline_record_rows': mode, 'offline_record_prior': 'full-v1'}

    def build(arg, rng, *, build_dir, reuse_p1):
        assert arg == stem and tiles.bound_dtype() == 'float32'
        assert reuse_p1 is (mode == op.NATIVE_ROWS[1])
        seen.append('native')
        return SimpleNamespace(net=None, admission_identity=lambda: tags)

    def reference(arg, rng, dtype=None):
        assert dtype == 'float64'
        seen.append('reference')
        return SimpleNamespace(net=None)

    def bind(config):
        for dtype in ('float64', 'float32'):
            rp.make_record_planner(stem, None, dtype)
        assert tiles.ENV not in os.environ
        return {}

    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.delenv(tiles.ENV, raising=False)
    monkeypatch.setattr(tiles, 'attest', lambda bot: bot)
    monkeypatch.setattr(native, 'make_native_record_planner', build)
    monkeypatch.setattr(rp, 'make_record_planner', reference)
    monkeypatch.setattr(vc, 'install', lambda net, verify: None)
    monkeypatch.setattr(openhex_arena, 'bind_tiles', bind)
    monkeypatch.setattr(op, '_play', lambda task: rp.make_record_planner(stem, None))
    cfg = {**op.load_config(DECL, host='mini'), 'record_rows': mode, 'perf': {'view_context': True}}
    monkeypatch.setattr(op, 'load_record_builds', lambda: {'mock': True})
    monkeypatch.setattr(op, 'check_record_builds', lambda builds: None)
    assert op.bind_ours_tiles(cfg) == {**tags, 'native_builds': {'mock': True}}
    with pytest.raises(op.Refused, match='unbound'):
        op.play((1, 0, cfg))
    monkeypatch.setenv(tiles.ENV, 'float32')
    op.play((1, 0, cfg))
    assert seen == ['reference', 'native', 'native']
    tags.clear()
    with pytest.raises(op.Refused, match='prior'):
        op.play((1, 0, cfg))
    assert rp.make_record_planner is reference


@pytest.mark.parametrize('name', ['v3_accel', 'fast_encode'])
@pytest.mark.parametrize('drift', ['binary', 'receipt', 'missing', 'loaded'])
def test_build_drift_before_worker_or_publication(tmp_path, monkeypatch, name, drift):
    from tools.openhex import fast_encode, v3_accel

    root = tmp_path / 'build'
    monkeypatch.setattr(op, 'NATIVE_DIR', root)
    monkeypatch.setattr(op, 'current_identity', lambda cfg: {})
    dirs = {'v3_accel': root, 'fast_encode': root / 'setup'}
    modules = {'v3_accel': v3_accel, 'fast_encode': fast_encode}
    for key, module in modules.items():
        directory = dirs[key]
        directory.mkdir()
        binary = directory / module.BINARY_NAME
        binary.write_bytes(key.encode())
        receipt = {'binary': binary.name, 'binary_sha256': op.file_sha(binary)}
        (directory / 'build.json').write_text(json.dumps(receipt))
        monkeypatch.setattr(module, 'load_library', lambda target, r=receipt: (None, r))

    builds = op.load_record_builds()
    pinned = json.loads(json.dumps(builds))
    assert op.load_record_builds(pinned) == builds
    ident = {'tiles': {'native_builds': pinned}}
    cfg = {'record_rows': op.NATIVE_ROWS[0]}
    out = tmp_path / 'session'
    op.verify_session(cfg, ident, out, 'good')
    directory = dirs[name]
    if drift == 'loaded':
        monkeypatch.setattr(modules[name], 'load_library', lambda target: (None, {}))
        with pytest.raises(op.Refused, match='loaded native builds'):
            op.load_record_builds(pinned)
        return
    if drift == 'binary':
        (directory / modules[name].BINARY_NAME).write_bytes(b'changed')
    elif drift == 'receipt':
        (directory / 'build.json').write_text(json.dumps({**builds[name], 'platform': 'different'}))
    else:
        (directory / 'build.json').unlink()
    monkeypatch.setattr(modules[name], 'load_library', lambda target: pytest.fail('must not rebuild'))
    with pytest.raises(op.Refused, match=name if drift != 'missing' else 'cannot verify'):
        op.load_record_builds(pinned)
    with pytest.raises(op.Refused, match='native build drift'):
        op.verify_session(cfg, ident, out, 'bad')
    assert op.invalid_sessions(out) == {'bad'}
