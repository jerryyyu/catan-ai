"""value_arms.py --stream (scripts/value_stream.py, scripts/row_stream.py): bit parity with the in-RAM path, the
require-all-rows refusals, exactly-once accounting across roots and host slices, pins, stride/dedup, malformed shards."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')
DECL = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())


def _compact_fixture():
    spec = importlib.util.spec_from_file_location('tvc', ROOT / 'tests' / 'test_value_compact.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _synth_cfg(tmp, *, roots=(('a', ('ultra', 'mini')), ('b', ('ultra',))), new_root=None, games=12, shard=3,
               rows=8, test=3, dup=0.):
    from tests import stream_synth
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {}
    for i, (name, hosts) in enumerate(roots):
        dirs, decl = stream_synth.write_root(tmp / 'runs', name, train_games=games, test_games=test, shard_games=shard,
                                             rows_per_game=rows, hosts=hosts, seed=i, lo=1000 * (i + 1),
                                             dup=dup)
        entry = {'shards': [str(d) for d in dirs] if len(dirs) > 1 else str(dirs[0]), 'declaration': str(decl)}
        if name == new_root:
            cfg['new_root'] = {'name': name, **entry}
        else:
            cfg['roots'][name] = entry
    cfg['selection'] = [n for n, _ in roots]
    cfg['common'].update(validation_games=3, batch=16, epochs=2)
    cfg['arms'] = {'s': {'data': [n for n, _ in roots] if not new_root else 'all roots + new_root'}}
    path = tmp / 'cfg.json'
    path.write_text(json.dumps(cfg))
    return cfg, path


def _run(path, out, *extra):
    from scripts import value_arms as va
    return va.main(['--config', str(path), '--arm', 's', '--runs', '/', '--out', str(out), '--device', 'cpu',
                    '--stream', *extra])


@pytest.mark.parametrize('storage', [None, 'compact-u8f16'])
def test_stream_equals_the_in_ram_path_bit_for_bit(tmp_path, storage):
    torch = pytest.importorskip('torch')
    from scripts import value_arms as va
    tvc = _compact_fixture()
    cfg = tvc._cfg(tmp_path, storage)
    conf = tmp_path / 'arms.json'
    conf.write_text(json.dumps(cfg))
    base = ['--config', str(conf), '--arm', 's1', '--runs', '/', '--device', 'cpu', '--epochs', '2']
    a = va.main([*base, '--out', str(tmp_path / 'ram')])
    b = va.main([*base, '--out', str(tmp_path / 'stream'), '--stream', '--stream-groups', '1', '--no-group-shuffle',
                 '--read-workers', '1'])
    assert [(h['train_loss'], h['val_bce'], h['val_auc']) for h in a['history']] == \
        [(h['train_loss'], h['val_bce'], h['val_auc']) for h in b['history']]
    assert a['fit_rows'] == b['fit_rows'] and a['selection_val_rows'] == b['selection_val_rows']
    pa = torch.load(tmp_path / 'ram' / 's1.pt', weights_only=False)
    pb = torch.load(tmp_path / 'stream' / 's1.pt', weights_only=False)
    assert torch.equal(pa['mean'], pb['mean']) and torch.equal(pa['sd'], pb['sd'])
    assert all(torch.equal(pa['state'][k], pb['state'][k]) for k in pa['state'])
    for name in ('original', 'roll'):   # same identities as the in-RAM checkpoint records
        for key in ('identity', 'arrays_sha256', 'done_sha256'):
            assert pa['train'][name][key] == pb['train'][name][key]
    assert all(c['exactly_once'] for c in b['stream']['coverage'])
    if storage:
        assert pa['storage']['integer_columns'] == pb['storage']['integer_columns']


def test_require_all_rows_refuses_any_sample_or_cap(tmp_path):
    pytest.importorskip('torch')
    from scripts import value_arms as va
    cfg, path = _synth_cfg(tmp_path)
    for i, extra in enumerate([('--stride', '2'), ('--dedup',), ('--max-shards', '1'), ('--max-rows', '10')]):
        with pytest.raises(ValueError, match='require-all-rows|max-rows'):
            _run(path, tmp_path / f'o{i}', '--require-all-rows', *extra)
    cfg['arms']['s']['sample'] = {'a': 5}
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='sample'):
        _run(path, tmp_path / 'os', '--require-all-rows')
    del cfg['arms']['s']['sample']
    cfg['require_all_rows'] = True
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='require-all-rows'):
        _run(path, tmp_path / 'od', '--dedup')            # the declaration's flag binds too
    with pytest.raises(ValueError, match='--stream'):
        va.main(['--config', str(path), '--arm', 's', '--runs', '/', '--out', str(tmp_path / 'or')])


def test_exactly_once_across_roots_and_host_slices(tmp_path):
    pytest.importorskip('torch')
    from scripts import row_stream as rs
    cfg, path = _synth_cfg(tmp_path, roots=(('a', ('ultra', 'mini')), ('b', ('ultra',)), ('c', ('ultra', 'mini'))),
                           new_root='c')
    seal = rs.root_slices([Path(p) for p in cfg['new_root']['shards']])[1]
    with pytest.raises(ValueError, match='pinned'):
        _run(path, tmp_path / 'nopin', '--require-all-rows')
    with pytest.raises(ValueError, match='differs from --pin-root'):
        _run(path, tmp_path / 'badpin', '--pin-root', 'c=' + '0' * 64)
    with pytest.raises(ValueError, match='does not train on'):
        _run(path, tmp_path / 'stray', '--pin-root', f'c={seal}', '--pin-root', f'z={seal}')
    out = _run(path, tmp_path / 'o', '--require-all-rows', '--pin-root', f'c={seal}', '--stream-groups', '3',
               '--read-workers', '3')
    s = out['stream']
    assert s['require_all_rows'] and s['pins'] == {'c': seal} and s['groups'] == 3
    assert out['train']['c']['seal_sha256'] == seal and out['train']['c']['pinned']
    per = s['rows']
    assert set(per) == {'a', 'b', 'c'}
    for r in per.values():
        assert r['rows_fit'] + r['rows_validation'] == r['rows_sealed'] == 12 * 8 and r['rows_validation'] == 3 * 8
    shards = sorted(f'{n}/train-{i:04d}' for n in 'abc' for i in range(4))
    assert len(s['coverage']) == 2
    for c in s['coverage']:
        assert c['exactly_once'] and c['expected_digest'] == c['visited_digest']
        assert c['rows_visited'] == sum(r['rows_fit'] for r in per.values())
        flat = [x for g in c['groups'] for x in g]
        assert sorted(flat) == shards                     # every shard in exactly one group per epoch
        assert all({x.split('/')[0] for x in g} == {'a', 'b', 'c'} for g in c['groups'])   # stratified
    assert s['coverage'][0]['groups'] != s['coverage'][1]['groups']   # reshuffled per epoch


def test_stride_and_dedup_are_explicit_and_accounted(tmp_path):
    pytest.importorskip('torch')
    from scripts import row_stream as rs
    from tests import stream_synth
    cfg, path = _synth_cfg(tmp_path, roots=(('a', ('ultra',)),), dup=.3)
    out = _run(path, tmp_path / 's2', '--stride', '2', '--stride-offset', '1')
    r = out['stream']['rows']['a']
    assert r['rows_stride_dropped'] == (12 - 3) * 8 // 2 and r['rows_fit'] == (12 - 3) * 8 // 2
    assert out['stream']['selection']['stride'] == 2 and all(c['exactly_once'] for c in out['stream']['coverage'])
    x = stream_synth.value_rows(np.random.default_rng(0), [1, 2], 4, 1324)
    keys = rs.row_keys(x['x'], x['y'])
    dup = np.concatenate([x['x'], x['x'][:3]])
    k2 = rs.row_keys(dup, np.concatenate([x['y'], x['y'][:3]]))
    assert np.array_equal(k2[-3:], keys[:3]) and len(np.unique(keys.view([('a', '<u8'), ('b', '<u8')]))) == len(keys)
    out = _run(path, tmp_path / 'dd', '--dedup')     # synthetic rows repeat within a game: dedup drops some
    r = out['stream']['rows']['a']
    assert r['rows_dedup_dropped'] > 0 and r['rows_fit'] + r['rows_dedup_dropped'] == (12 - 3) * 8


def test_coverage_detects_a_double_or_missing_visit():
    from scripts import row_stream as rs
    fit = np.array([True, True, False, True])
    p = rs.ShardPlan('a', (0, 'train-0000'), 4, ~fit, fit, 0, 0, 'd' * 64)
    cov = rs.Coverage([p])
    cov.visit(p, np.array([0, 1, 3]))
    assert cov.close()['exactly_once']
    cov.visit(p, np.array([1]))
    with pytest.raises(ValueError, match='exactly once'):
        cov.close()
    cov = rs.Coverage([p])
    cov.visit(p, np.array([0, 3]))
    with pytest.raises(ValueError, match='exactly once'):
        cov.close()


def test_malformed_or_tampered_shards_refuse(tmp_path):
    from scripts import row_stream as rs
    cfg, path = _synth_cfg(tmp_path, roots=(('a', ('ultra',)),))
    roots = rs.bind_roots(cfg, '/', ['a'], {})
    root = roots['a']
    key = root.shards('train')[0]
    assert len(rs.read_shard(root, key, 'train')['y']) == 3 * 8
    npz = root.dirs[0] / f'{key[1]}.npz'
    good = npz.read_bytes()
    npz.write_bytes(good[:100] + bytes([good[100] ^ 1]) + good[101:])
    with pytest.raises(ValueError, match='sha256'):
        rs.read_shard(root, key, 'train')
    npz.write_bytes(good)
    import io
    with np.load(io.BytesIO(good)) as z:
        arrays = {k: z[k] for k in z.files}
    for _, broken in (('missing', {k: v for k, v in arrays.items() if k != 'game'}),
                         ('nonfinite', {**arrays, 'x': np.where(np.arange(arrays['x'].shape[1]) == 3, np.float16(np.inf),
                                                                arrays['x'])}),
                         ('ragged', {**arrays, 'y': arrays['y'][:-1]})):
        buf = io.BytesIO()
        np.savez_compressed(buf, **broken)
        npz.write_bytes(buf.getvalue())
        meta = json.loads((root.dirs[0] / f'{key[1]}.json').read_text())
        meta['npz_sha256'] = rs.sha256_file(npz)
        (root.dirs[0] / f'{key[1]}.json').write_text(json.dumps(meta))
        done = json.loads((root.dirs[0] / 'DONE.json').read_text())
        done['shards'][key[1]] = meta['npz_sha256']
        (root.dirs[0] / 'DONE.json').write_text(json.dumps(done))
        fresh = rs.bind_roots(cfg, '/', ['a'], {})['a']
        with pytest.raises(ValueError, match='malformed'):
            rs.read_shard(fresh, key, 'train')
    (root.dirs[0] / 'train-0001.npz').unlink()
    with pytest.raises(ValueError, match='missing on disk'):
        rs.bind_roots(cfg, '/', ['a'], {})


def test_a_repeated_root_or_slice_refuses(tmp_path):
    from scripts import row_stream as rs
    cfg, _ = _synth_cfg(tmp_path, roots=(('a', ('ultra',)),))
    cfg['roots']['b'] = dict(cfg['roots']['a'])
    with pytest.raises(ValueError, match='same directory'):
        rs.bind_roots(cfg, '/', ['a', 'b'], {})
    import shutil
    shutil.copytree(cfg['roots']['a']['shards'], tmp_path / 'copy')
    cfg['roots']['b'] = dict(cfg['roots']['a'], shards=str(tmp_path / 'copy'))
    with pytest.raises(ValueError, match='repeats'):
        rs.bind_roots(cfg, '/', ['a', 'b'], {})
    with pytest.raises(ValueError, match='distinct'):
        rs.root_slices([Path(cfg['roots']['a']['shards'])] * 2)


def test_candidate_run_gate_streams_test_rows_against_the_init_net(tmp_path):
    pytest.importorskip('torch')
    from scripts import row_stream as rs
    from scripts import value_stream_gate as gate
    cfg, path = _synth_cfg(tmp_path, roots=(('a', ('ultra',)), ('c', ('ultra', 'mini'))), new_root='c')
    seal = rs.root_slices([Path(p) for p in cfg['new_root']['shards']])[1]
    cfg['common']['epochs'] = 1
    path.write_text(json.dumps(cfg))
    _run(path, tmp_path / 'init', '--pin-root', f'c={seal}')
    init_pt = tmp_path / 'init' / 's.pt'
    cand = json.loads(json.dumps(cfg))
    cand['init'] = {'arm': 's', 'declaration': str(path), 'pt': str(init_pt),
                    'pt_sha256': rs.sha256_file(init_pt)}
    cand['arms'] = {'cand': {'data': 'all roots + new_root', 'init_from': 'init'}}
    cand['gate'] = {'candidate': 'cand', 'tests': {
        'new_test': {'auc_lcb_gt': -0.005},
        'gs_table': {'lineups': ['gs3'], 'auc_point_gt': 0.0},
        'fixed': {'roots': ['a'], 'auc_lcb_gt': -0.005}}}
    cpath = tmp_path / 'cand.json'
    cpath.write_text(json.dumps(cand))
    from scripts import value_arms as va
    va.main(['--config', str(cpath), '--arm', 'cand', '--runs', '/', '--out', str(tmp_path / 'run'), '--device', 'cpu',
             '--stream', '--require-all-rows', '--pin-root', f'c={seal}'])
    va.main(['--config', str(cpath), '--arm', 'cand', '--runs', '/', '--out', str(tmp_path / 'smk'), '--device', 'cpu',
             '--stream', '--pin-root', f'c={seal}', '--epochs', '1'])
    with pytest.raises(ValueError, match='smoke'):   # --epochs makes a smoke checkpoint; the gate refuses it
        gate.main(['--config', str(cpath), '--runs', '/', '--candidate-run', str(tmp_path / 'smk'),
                   '--out', str(tmp_path / 'g0.json'), '--device', 'cpu'])
    from scripts import value_v3_gate   # the loop's argv: value_v3_gate.py --candidate-run delegates to value_stream_gate
    out = value_v3_gate.main(['--config', str(cpath), '--runs', '/', '--candidate-run', str(tmp_path / 'run'),
                              '--out', str(tmp_path / 'g.json'), '--device', 'cpu'])
    assert set(out['parts']) == {'new_test', 'gs_table', 'fixed'} and out['pass'] in (True, False)
    assert json.loads((tmp_path / 'g.json').read_text())['pass'] == out['pass']
    assert out['parts']['new_test']['rows'] == 3 * 8 and out['parts']['fixed']['rows'] == 3 * 8
    assert out['parts']['gs_table']['rows'] == 8    # one of the three test games is a gs3 game
    assert set(out['checks']) == {'new_test', 'gs_table', 'fixed'}
    assert out['candidate']['model_sha256'] == rs.sha256_file(tmp_path / 'run' / 'cand.pt')
    assert gate.verdict({'t': {'auc_lcb_gt': -.005}}, {'t': {'lcb_1pct': -.004, 'diff': 0}}) == ({'t': True}, True)
    assert gate.verdict({'t': {'auc_point_gt': 0}}, {'t': {'lcb_1pct': 1, 'diff': 0}}) == ({'t': False}, False)
    # a root whose seal moved after training refuses
    done = Path(cfg['new_root']['shards'][1]) / 'DONE.json'
    done.write_text(done.read_text() + ' ')
    with pytest.raises(ValueError, match='pin-root'):
        gate.main(['--config', str(cpath), '--runs', '/', '--candidate-run', str(tmp_path / 'run'),
                   '--out', str(tmp_path / 'g2.json'), '--device', 'cpu', '--max-shards', '9'])


def test_merged_json_must_bind_every_slice_digest(tmp_path):
    """Codex HOLD @e33d015 item 2: MERGED.json binds complete, verified per-slice DONE digests; no aliases."""
    from scripts import row_stream as rs
    cfg, _ = _synth_cfg(tmp_path, roots=(('a', ('ultra', 'mini')),))
    dirs = [Path(p) for p in cfg['roots']['a']['shards']]
    top = dirs[0].parent
    merged = top / 'MERGED.json'
    good = {'slices': [d.name for d in dirs], 'done_sha256': {d.name: rs.sha256_file(d / 'DONE.json') for d in dirs}}
    merged.write_text(json.dumps(good))
    got, seal, kind = rs.root_slices(top)
    assert [d.name for d in got] == [d.name for d in dirs] and kind == 'MERGED.json'
    bad = [{'slices': good['slices']},                                                         # no digests
           {**good, 'done_sha256': {dirs[0].name: good['done_sha256'][dirs[0].name]}},          # partial
           {**good, 'done_sha256': {**good['done_sha256'], 'extra': '0' * 64}},                 # extra entry
           {'slices': [*good['slices'], f'./{dirs[0].name}'],                                    # alias
            'done_sha256': {**good['done_sha256'], f'./{dirs[0].name}': good['done_sha256'][dirs[0].name]}},
           {**good, 'slices': [good['slices'][0]] * 2}]                                          # listed twice
    for doc in bad:
        merged.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match='MERGED|slice'):
            rs.root_slices(top)
    merged.write_text(json.dumps(good))
    done = json.loads((dirs[1] / 'DONE.json').read_text())
    del done['shards']['train-0001']                                                             # inventory edited
    (dirs[1] / 'DONE.json').write_text(json.dumps(done))
    with pytest.raises(ValueError, match='differs'):
        rs.root_slices(top)
