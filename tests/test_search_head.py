"""scripts/search_head.py: policy targets (teacher > search softmax > chosen), drop rules, malformed-shard refusals,
shard-wise training on a frozen trunk with exactly-once coverage, the feature cache and the gate."""
import json
import math
import sys
import weakref
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')
DECL = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())


def _arrays(decisions):
    """Search arrays from [(plans: [(first_move, raw, log_prior, chosen, teacher, n_rows)], ...)] (game 7)."""
    rows, plans = [], []
    for d, ps in enumerate(decisions):
        rows.append((7, d, -1, 1.))
        for i, (fm, raw, prior, chosen, teacher, n) in enumerate(ps):
            plans.append((7, d, i, fm, raw, prior, chosen, teacher))
            rows += [(7, d, i, 1. / n)] * n if n else []
    cols = list(zip(*plans))
    return {'x': np.zeros((len(rows), 4), np.float16), 'game': np.asarray([r[0] for r in rows], np.int64),
            'decision': np.asarray([r[1] for r in rows], np.int32), 'plan': np.asarray([r[2] for r in rows], np.int16),
            'weight': np.asarray([r[3] for r in rows], np.float32),
            'p_game': np.asarray(cols[0], np.int64), 'p_decision': np.asarray(cols[1], np.int32),
            'p_plan': np.asarray(cols[2], np.int16), 'p_first_move': np.asarray(cols[3], np.int16),
            'p_raw': np.asarray(cols[4], np.float32), 'p_log_prior': np.asarray(cols[5], np.float32),
            'p_chosen': np.asarray(cols[6], bool), 'p_teacher': np.asarray(cols[7], bool)}


NAN, INF = float('nan'), float('inf')
CASES = [
    [(0, 1.0, -1., True, False, 1), (1, 0.0, -.5, False, False, 1), (1, 0.5, -.5, False, False, 2)],   # search
    [(0, 0.0, -.2, True, False, 1), (1, 0.0, -2., False, False, 1), (2, 2.0, NAN, False, True, 1)],    # teacher
    [(0, NAN, -1., False, False, 1), (1, NAN, -.1, True, False, 1)],                                    # chosen
    [(0, 0.3, -1., True, False, 1), (0, 0.1, -1., False, False, 1)],                                    # one move
    [(0, 0.3, -1., True, False, 1), (1, 0.1, -1., False, False, 0)],                                    # no rows
    [(0, INF, -1., True, False, 1), (1, INF, -1., False, False, 1), (2, 5., -1., False, False, 1)],      # win
]


@pytest.mark.parametrize('temperature', [1.0, 0.25])
def test_targets_prefer_teacher_then_search_softmax_then_chosen(temperature):
    from scripts import search_head as sh
    m = sh.build_menus(_arrays(CASES), temperature)
    assert list(m.game) == [7] * 4 and m.stats['kept'] == 4 and m.stats['dropped'] == {'single_first_move': 1, 'plan_without_rows': 1,
                                                            'no_target': 0}
    assert m.stats['sources'] == {'teacher': 1, 'search': 2, 'chosen': 1}
    assert [sh.SOURCES[s] for s in m.source] == ['search', 'teacher', 'chosen', 'search']

    def soft(v):
        e = np.exp(np.asarray(v) / temperature - max(v) / temperature)
        return e / e.sum()

    t = [m.group_target[m.group_start[d]:m.group_start[d] + m.group_len[d]] for d in range(len(m))]
    s0 = soft([1.0, 0.0, 0.5])
    assert np.allclose(t[0], [s0[0], s0[1] + s0[2]], atol=1e-6)
    assert np.allclose(t[1], soft([0.0, 0.0, 2.0]), atol=1e-6)          # teacher plan joins the softmax
    assert np.array_equal(t[2], [0., 1.])                                # chosen fallback: one-hot
    assert np.allclose(t[3], [.5, .5, 0.])                               # immediate wins share the mass
    assert all(math.isclose(float(v.sum()), 1., abs_tol=1e-6) for v in t)
    g = m.group_start
    assert list(m.chosen_group - g) == [0, 0, 1, 0]
    assert list(m.teacher_group) == [-1, g[1] + 2, -1, -1]
    assert list(np.where(m.prior_group >= 0, m.prior_group - g, -1)) == [1, 0, 1, 0]   # NaN teacher prior masked
    assert m.row_len[0] == 4 and np.allclose(m.row_w[m.row_start[0]:m.row_start[0] + 4], [1, 1, .5, .5])
    sub = m.subset(np.array([3, 1]))
    assert len(sub) == 2 and sub.group_start[0] == 0 and np.allclose(sub.group_target[:3], t[3])
    assert np.array_equal(sub.row_x, np.concatenate([m.row_x[m.row_start[3]:m.row_start[3] + m.row_len[3]],
                                                     m.row_x[m.row_start[1]:m.row_start[1] + m.row_len[1]]]))


def test_missing_rows_only_ignored_for_excluded_teacher():
    from scripts import search_head as sh
    searched = [(0, INF, -1., True, False, 1), (1, 0., -1., False, False, 1)]
    # A finite teacher has zero target mass here but still needs rows.
    # A NaN teacher triggers chosen fallback and is excluded before the row check.
    m = sh.build_menus(_arrays([searched + [(2, score, NAN, False, True, 0)]
                                for score in (0., NAN)]), 1.)
    assert m.stats['dropped']['plan_without_rows'] == 1
    assert m.stats['sources'] == {'teacher': 0, 'search': 0, 'chosen': 1}
    assert list(m.plan_teacher) == [False, False]
    assert list(m.group_target) == [1., 0.]


def test_malformed_search_arrays_refuse():
    from scripts import search_head as sh
    a = _arrays(CASES[:1])
    two = {**a, 'p_chosen': np.ones_like(a['p_chosen'])}
    with pytest.raises(ValueError, match='exactly one chosen'):
        sh.build_menus(two, 1.)
    stray = {**a, 'plan': np.where(a['plan'] == 2, 9, a['plan']).astype(np.int16)}
    with pytest.raises(ValueError, match='not recorded'):
        sh.build_menus(stray, 1.)
    dup = {k: (np.concatenate([v, v[:1]]) if k.startswith('p_') else v) for k, v in a.items()}
    with pytest.raises(ValueError, match='twice'):
        sh.build_menus(dup, 1.)
    big = {**a, 'p_decision': np.full_like(a['p_decision'], 1 << 16)}
    with pytest.raises(ValueError, match='out of range'):
        sh.build_menus(big, 1.)
    with pytest.raises(ValueError, match='temperature'):
        sh.build_menus(a, 0.)


def _roots(tmp):
    from tests import stream_synth
    dirs, decl = stream_synth.write_root(tmp / 'runs', 'gen', train_games=12, test_games=6, shard_games=3,
                                         rows_per_game=8, hosts=('ultra', 'mini'), seed=3, lo=5000,
                                         search={'decisions_per_game': 5, 'plans_per_decision': 5, 'teacher_share': .3})
    return dirs, decl


def test_search_shard_checks_partial_final_batch(tmp_path, monkeypatch):
    from scripts import search_head as sh
    dirs, _ = _roots(tmp_path)
    root = sh.SearchRoot(list(dirs))
    key = i, stem = root.shards('train')[0]
    arrays = sh.read_search_shard(root, key, 'train')
    for field in sh.ROW_KEYS:
        arrays[field] = np.resize(arrays[field], (8193,) if field != 'x' else (8193, 2))
    path = root.dirs[i] / 'search' / f'{stem}.npz'
    finite = np.isfinite
    batches = []

    def track(x):
        if x.ndim == 2:
            batches.append(len(x))
        return finite(x)

    monkeypatch.setattr(sh.np, 'isfinite', track)
    for last in (0., np.nan, np.inf):
        arrays['x'][-1, -1] = last
        np.savez(path, **arrays)
        root.done[i]['shard_files_sha256'][stem]['search.npz'] = sh.rs.sha256_file(path)
        batches.clear()
        if last == 0.:
            assert sh.read_search_shard(root, key, 'train')['x'].tobytes() == arrays['x'].tobytes()
        else:
            with pytest.raises(ValueError, match='finite float16'):
                sh.read_search_shard(root, key, 'train')
        assert batches == [8192, 1]


def test_search_shard_tampering_and_format_refuse(tmp_path):
    from scripts import search_head as sh
    dirs, _ = _roots(tmp_path)
    root = sh.SearchRoot(list(dirs))
    keys = root.shards('train')
    assert [k[1] for k in keys] == [f'train-{i:04d}' for i in range(4)] and {k[0] for k in keys} == {0, 1}
    a = sh.read_search_shard(root, keys[0], 'train', with_lines=True)
    assert len(a['lines']) == 3 * 5 and a['x'].shape[1] == 1324
    path = root.dirs[keys[0][0]] / 'search' / f'{keys[0][1]}.npz'
    good = path.read_bytes()
    path.write_bytes(good[:100] + bytes([good[100] ^ 1]) + good[101:])
    with pytest.raises(ValueError, match='sealed sha256'):
        sh.read_search_shard(root, keys[0], 'train')
    path.write_bytes(good)
    done = json.loads((dirs[1] / 'DONE.json').read_text())
    del done['shard_files_sha256']['train-0001']['search.npz']
    (dirs[1] / 'DONE.json').write_text(json.dumps(done))
    with pytest.raises(ValueError, match='no sealed search recording'):
        sh.SearchRoot(list(dirs)).shards('train')


@pytest.mark.parametrize('held', [3, 2])
def test_train_on_frozen_trunk_then_gate(tmp_path, held, monkeypatch):
    # Preserve the original whole-shard case and exercise a mixed final shard.
    pytest.importorskip('torch')
    from scripts import row_stream as rs
    from scripts import search_head as sh
    from scripts import value_arms as va
    dirs, decl = _roots(tmp_path)
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'gen': {'shards': [str(d) for d in dirs], 'declaration': str(decl)}}
    cfg['selection'] = ['gen']
    cfg['common'].update(validation_games=3, batch=16, epochs=1)
    cfg['arms'] = {'v': {'data': ['gen']}}
    vpath = tmp_path / 'value.json'
    vpath.write_text(json.dumps(cfg))
    va.main(['--config', str(vpath), '--arm', 'v', '--runs', '/', '--out', str(tmp_path / 'value'), '--device', 'cpu',
             '--stream', '--require-all-rows'])
    assert json.loads((tmp_path / 'value' / 'DONE.json').read_text())['model_sha256'] == \
        rs.sha256_file(tmp_path / 'value' / 'v.pt')
    head = {'arms': {'h': {'trunk': 'frozen', 'recipe': {'epochs': 2, 'validation_games': held,
                                                         'decisions_per_step': 8}}}}
    hpath = tmp_path / 'head.json'
    hpath.write_text(json.dumps(head))
    # Fail before publishing a shard or starting a pool on a full cache volume.
    from types import SimpleNamespace
    cache = tmp_path / 'external-cache'
    flags = ['--feature-workers', '2'] if held == 2 else []

    def no_space(path):
        assert path == (cache / 'compact' if flags else cache)
        return SimpleNamespace(free=0)

    with monkeypatch.context() as patch:
        patch.setattr(sh, 'shutil', SimpleNamespace(disk_usage=no_space))
        with pytest.raises(ValueError, match='feature cache needs .* only 0 free'):
            sh.main(['--config', str(hpath), '--arm', 'h', '--runs', '/', '--search-records',
                     ','.join(str(d) for d in dirs), '--trunk-run', str(tmp_path / 'value'),
                     '--out', str(tmp_path / 'low'), '--device', 'cpu', '--feature-cache', str(cache), *flags])
    assert not list(cache.rglob('*.npy')) and not (tmp_path / 'low' / 'DONE.json').exists()
    out = sh.main(['--config', str(hpath), '--arm', 'h', '--runs', '/', '--search-records',
                   ','.join(str(d) for d in dirs), '--trunk-run', str(tmp_path / 'value'),
                   '--out', str(tmp_path / 'head'), '--device', 'cpu', '--shards-per-group', '3'])
    assert not out['smoke'] and len(out['coverage']) == 2
    fit = (12 - held) * 5
    assert out['targets']['decisions'] == 12 * 5 and out['targets']['kept'] == 12 * 5
    for c in out['coverage']:
        assert c['exactly_once'] and c['decisions'] == fit
        assert sorted(x for g in c['groups'] for x in g) == sorted(f'gen-{h}/train-{i:04d}' for h, i in
                                                                    (('ultra', 0), ('mini', 1), ('ultra', 2), ('mini', 3)))
    assert out['feature_seconds']['cache_read'] > 0                     # epoch 2 reads the per-shard cache
    assert len(list((tmp_path / 'head' / 'features').glob('*.f16.npy'))) == 4
    assert out['targets']['sources']['teacher'] > 0 and out['value_identity']['probe_logits_equal']
    assert json.loads((tmp_path / 'head' / 'DONE.json').read_text())['model_sha256'] == out['model_sha256']
    # Same seeded training, including validation, across sliced roots and a short final group.
    parallel = sh.main(['--config', str(hpath), '--arm', 'h', '--runs', '/', '--search-records',
                        ','.join(str(d) for d in dirs), '--trunk-run', str(tmp_path / 'value'),
                        '--out', str(tmp_path / 'parallel'), '--device', 'cpu', '--shards-per-group', '3',
                        '--feature-workers', '2'])
    for field in ('coverage', 'targets', 'chosen_epoch', 'value_identity'):
        assert parallel[field] == out[field]
    for a, b in zip(parallel['history'], out['history']):
        # The original whole-shard case has an empty fit group in epoch 2
        # (board #1, comment 7850196180). Compare bytes even for that NaN.
        for k in ('train_ce', 'val_ce', 'val_top1_search'):
            assert np.float64(a[k]).tobytes() == np.float64(b[k]).tobytes()
            if held == 2:
                assert math.isfinite(b[k])
    import torch

    def state(run):
        return torch.load(tmp_path / run / 'h.pt', map_location='cpu', weights_only=False)['head_state']

    serial, pooled = state('head'), state('parallel')
    assert all(serial[k].numpy().tobytes() == pooled[k].numpy().tobytes() for k in serial)
    root = sh.SearchRoot(list(dirs))
    compact = Path(parallel['feature_cache'])
    for key in root.shards('train'):
        name = sh._feature_name((0, key))
        path = compact / f'{name}.f16.npy'
        assert rs.sha256_file(path) == parallel['feature_extraction']['shards'][name]['sha256']
        full = np.load(Path(out['feature_cache']) / path.name)
        menu = sh.build_menus(sh.read_search_shard(root, key, 'train'), 1.)
        used = np.unique(menu.row_x)
        assert len(used) < len(full)
        assert np.load(path).tobytes() == full[used].tobytes()
    store = sh.FeatureStore([root], type('T', (), {'encoder': 'v2'})(), 1., compact, 'train', compact=True)
    store.digests[name] = rs.sha256_file(path)
    path.write_bytes(b'broken')
    with pytest.raises(ValueError, match='feature cache changed'):
        store.get((0, key))
    g = sh.main(['--config', str(hpath), '--arm', 'h', '--gate', '--run', str(tmp_path / 'head'),
                 '--out', str(tmp_path / 'head' / 'gate.json'), '--device', 'cpu'])
    assert g['checks']['value_identity'] is True and g['pass'] in (True, False)
    sa = g['search_agreement']
    assert sa['draws'] == 4000 and sa['seed'] == 17207 and sa['decisions'] + sa['prior_masked_decisions'] == 6 * 5
    assert g['test']['teacher_decisions'] > 0 and 0 <= g['test']['top1_search'] <= 1
    with pytest.raises(FileExistsError):
        sh.main(['--config', str(hpath), '--arm', 'h', '--runs', '/', '--search-records', str(dirs[0]),
                 '--trunk-run', str(tmp_path / 'value'), '--out', str(tmp_path / 'head')])


def test_loop_entry_points_expose_the_required_flags():
    """#532's runner greps each tool's --help for its requires_flags."""
    import subprocess
    for script, flags in (('value_arms.py', ('--stream', '--pin-root', '--require-all-rows')),
                          ('value_v3_gate.py', ('--candidate-run',)),
                          ('train_tiles_policy.py', ('--search-records', '--trunk-run', '--gate'))):
        out = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), '--help'], capture_output=True,
                             text=True, check=True).stdout
        assert all(f in out for f in flags), script


def test_a_smoke_trunk_makes_a_smoke_head_and_gate(tmp_path):
    """Codex HOLD @e33d015 item 1: a smoke value run (--epochs) must not yield a full head or an eligible gate."""
    pytest.importorskip('torch')
    from scripts import search_head as sh
    from scripts import value_arms as va
    dirs, decl = _roots(tmp_path)
    cfg = json.loads(json.dumps(DECL))
    cfg['roots'] = {'gen': {'shards': [str(d) for d in dirs], 'declaration': str(decl)}}
    cfg['selection'] = ['gen']
    cfg['common'].update(validation_games=3, batch=16, epochs=1)
    cfg['arms'] = {'v': {'data': ['gen']}}
    (tmp_path / 'v.json').write_text(json.dumps(cfg))
    base = ['--config', str(tmp_path / 'v.json'), '--arm', 'v', '--runs', '/', '--device', 'cpu', '--stream']
    va.main([*base, '--out', str(tmp_path / 'smoke'), '--epochs', '1'])           # CLI override: smoke trunk
    va.main([*base, '--out', str(tmp_path / 'full')])
    (tmp_path / 'h.json').write_text(json.dumps({'arms': {'h': {'trunk': 'frozen', 'recipe': {
        'epochs': 1, 'validation_games': 3, 'decisions_per_step': 8}}}}))
    records = ','.join(str(d) for d in dirs)
    head = ['--config', str(tmp_path / 'h.json'), '--arm', 'h', '--search-records', records, '--device', 'cpu']
    cases = {'smoke-trunk': ['--trunk-run', str(tmp_path / 'smoke')],
             'smoke-head': ['--trunk-run', str(tmp_path / 'full'), '--epochs', '1'],     # CLI override: smoke head
             'full': ['--trunk-run', str(tmp_path / 'full')]}
    for name, extra in cases.items():
        out = sh.main([*head, *extra, '--out', str(tmp_path / f'head-{name}')])
        g = sh.main(['--config', str(tmp_path / 'h.json'), '--arm', 'h', '--gate', '--run', str(tmp_path / f'head-{name}'),
                     '--out', str(tmp_path / f'{name}.json'), '--device', 'cpu'])
        assert out['smoke'] == g['smoke'] == (name != 'full'), name
        assert (g['pass'] is None) == (name != 'full'), name


def test_a_duplicated_host_directory_or_overlapping_roots_refuse(tmp_path):
    """Codex HOLD @e33d015 item 3: a copy of a host slice under another path must not count twice."""
    import shutil
    from scripts import search_head as sh
    dirs, _ = _roots(tmp_path)
    copy = tmp_path / 'runs' / 'gen-ultra-copy'
    shutil.copytree(dirs[0], copy)
    assert len(sh.SearchRoot(list(dirs)).shards('train')) == 4                  # the legitimate host split
    with pytest.raises(ValueError, match='also in slice'):
        sh.SearchRoot([*dirs, copy]).shards('train')                           # would be six shards
    sh.check_disjoint([sh.SearchRoot(list(dirs))])
    with pytest.raises(ValueError, match='same search digest|overlap'):
        sh.check_disjoint([sh.SearchRoot(list(dirs)), sh.SearchRoot(copy)])
    with pytest.raises(ValueError, match='same search digest|overlap'):
        sh.check_disjoint([sh.SearchRoot(dirs[1]), sh.SearchRoot(dirs[0]), sh.SearchRoot(copy)])
    sh.check_disjoint([sh.SearchRoot(dirs[0]), sh.SearchRoot(dirs[1])])          # hosts as two roots: fine


@pytest.mark.parametrize('teacher_move', [2, 1])
def test_gate_agreement_ignores_teacher_plans_even_within_groups(teacher_move):
    """Codex board issuecomment-7838818598: a teacher plan (a new first move, or one sharing a searched move's group)
    must not change the head's paired search pick; it still enters training targets and the teacher diagnostic."""
    torch = pytest.importorskip('torch')
    from scripts import search_head as sh
    searched = [(0, 1., -.1, True, False, 1), (1, 0., -2., False, False, 1)]
    for plans, head_hit in ((searched, True), (searched + [(teacher_move, 2., NAN, False, True, 1)], True)):
        arrays = _arrays([plans])
        feats = np.zeros((len(arrays['game']), 1), np.float32)
        for r, plan in enumerate(arrays['plan']):   # row score = 1, 0, 2 for plans 0, 1 and the teacher
            feats[r, 0] = (1., 0., 2.)[plan] if plan >= 0 else 0.
        m = sh.build_menus(arrays, 1.)
        assert len(m) == 1 and m.prior_group[0] == m.chosen_group[0]

        store = type('Store', (), {'get': lambda self, rk, out=(m, feats): out})()
        ev = sh.evaluate(torch, torch.nn.Identity(), store, [0], 'cpu', lambda mm: np.ones(len(mm), bool))
        h = ev['hits']
        assert h['head_prior'].tolist() == [int(head_hit)] and h['prior'].tolist() == [1]
        assert h['search'].tolist() == [True]
        if len(plans) == 3:   # the full menu (teacher included) would have missed: reported, never gated
            assert h['search_full_menu'].tolist() == [False] and ev['top1_search_full_menu'] == 0.
            assert ev['teacher_decisions'] == 1 and h['teacher'].tolist() == [1]
            assert m.source[0] == 0 and m.plan_teacher.sum() == 1               # teacher targets still train


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('native', [False, True])
def test_compact_v3_workers_preserve_used_bytes(tmp_path, device, native, monkeypatch):
    torch = pytest.importorskip('torch')
    from scripts import search_head as sh
    from tests import stream_synth
    from scripts import tiles_v3
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')

    dirs, _ = stream_synth.write_root(tmp_path, 'v3', train_games=6, test_games=3, shard_games=3,
                                      rows_per_game=8, seed=42, lo=5000,
                                      search={'decisions_per_game': 5, 'plans_per_decision': 5, 'v3': True})
    roots = [sh.SearchRoot(dirs)]
    keys = sh.shard_inputs(roots, 'train')
    size = dict(d=16, heads=2, mlp=32, layers=1)
    pt = tmp_path / 'v.pt'
    torch.save(dict(encoder='v3', size=size, state=tiles_v3.make_net_v3(torch, size).state_dict(),
                    mean=torch.zeros(1797), sd=torch.ones(1797)), pt)
    (tmp_path / 'v-train.json').write_text(json.dumps({'model_sha256': sh.rs.sha256_file(pt)}))
    trunk = sh.Trunk(torch, tmp_path, torch.device(device))
    serial = sh.FeatureStore(roots, trunk, 1., None, 'train')
    compact = sh.FeatureStore(roots, trunk, 1., tmp_path / 'compact', 'train', compact=True,
                              native_build=tmp_path / 'build' if native else None)
    stats = compact.precompute(keys, 2)
    if native:
        assert stats['native_reader']['binary_sha256'] == sh.rs.sha256_file(
            tmp_path / 'build' / stats['native_reader']['binary'])
    assert list(stats['shards']) == [sh._feature_name(k) for k in keys]
    for key in keys:
        old, full = serial.get(key)
        new, packed = compact.get(key)
        assert full[old.row_x].tobytes() == packed[new.row_x].tobytes()
        assert len(packed) == len(np.unique(old.row_x)) < len(full)

    if native and device == 'cpu':
        config = tmp_path / 'head.json'
        config.write_text(json.dumps({'arms': {'h': {'trunk': 'frozen', 'recipe': {
            'epochs': 1, 'validation_games': 1, 'probe_rows': 7, 'decisions_per_step': 8}}}}))
        inputs = []
        read, precompute = sh.read_search_shard, sh.FeatureStore.precompute

        def track_input(*args, **kwargs):
            arrays = read(*args, **kwargs)
            if 'x' in arrays:
                x = arrays['x']
                while isinstance(x.base, np.ndarray):
                    x = x.base
                inputs.append(weakref.ref(x))
            return arrays

        def check_release(*args, **kwargs):
            # A tiny NumPy view can pin the entire first shard in the parent.
            assert inputs and all(ref() is None for ref in inputs)
            return precompute(*args, **kwargs)

        checkpoints = []
        for name, flags in [('base', []), ('native', ['--feature-workers', '2', '--native-search-build',
                                                      str(tmp_path / 'build')])]:
            if flags:
                monkeypatch.setattr(sh, 'read_search_shard', track_input)
                monkeypatch.setattr(sh.FeatureStore, 'precompute', check_release)
            output = tmp_path / name
            sh.main(['--config', str(config), '--arm', 'h', '--search-records', str(dirs[0]),
                     '--trunk-run', str(tmp_path), '--out', str(output), '--device', device, *flags])
            checkpoints.append(torch.load(output / 'h.pt', map_location='cpu', weights_only=False))
        a, b = checkpoints
        for field in ('probe_sha256', 'probe_logits_sha256', 'val_ce'):
            assert a[field] == b[field]
        for k, value in a['head_state'].items():
            assert value.numpy().tobytes() == b['head_state'][k].numpy().tobytes()
