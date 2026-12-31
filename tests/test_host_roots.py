"""Two independently pinned host roots of one generation (value-data-r19-500k): loop cycle 1's inputs.

Codex preflight blocker (board #1, issuecomment-7831661472): the 500k declaration seals one root per host with a
host-specialized ``DONE.config.split`` and stems from ``train-0000`` on both hosts, so one ``r19_500k`` root (or a
MERGED.json over both) can never bind. These tests are that reproduction turned around: the c01 value and head
declarations bind and inventory both hosts as two roots, and every way of mixing them up refuses.
"""
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')
DECL = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())
C01_VALUE = ROOT / 'experiments' / 'loop' / 'c01' / 'loop-c01-value.json'
C01_HEAD = ROOT / 'experiments' / 'loop' / 'c01' / 'loop-c01-head.json'
R19 = json.loads((ROOT / 'experiments' / 'value-data-r19-500k.json').read_text())
NAMES = ['r19_500k_ultra', 'r19_500k_mini']


def _metadata_roots(runs):
    """Codex's offline reproduction: metadata and empty shard placeholders of both 500k host roots, sealed the way
    onpolicy_rows seals a host (config split = that host's split; host in DONE, identity and declaration)."""
    from scripts import row_stream as rs
    dirs, hashes = {}, {}
    for host, v in R19['hosts'].items():
        d = Path(runs) / f'value-data-r19-500k-{host}'
        d.mkdir(parents=True)
        conf = {k: R19.get(k) for k in rs.DATA_KEYS}
        conf['split'] = v['split']
        shards = {s: rs.sha256_text(host + s) for split in ('train', 'test') for s in rs.expected_shards(conf, split)}
        for s in shards:
            (d / f'{s}.npz').touch()
        done = {'config': conf, 'shards': shards, 'host': host, 'identity': {'host': host, 'split': v['split']},
                'declaration': {**R19, 'host': host, 'split': v['split']}}
        (d / 'DONE.json').write_text(json.dumps(done))
        dirs[host], hashes[host] = d, rs.sha256_file(d / 'DONE.json')
    return dirs, hashes


def _c01(hashes):
    cfg = json.loads(C01_VALUE.read_text())
    for name in NAMES:
        cfg['roots'][name]['pin'] = {'done_sha256': hashes[name.rsplit('_', 1)[1]]}
    return cfg


def test_c01_declares_two_pinned_host_roots_and_no_datagen():
    cfg = json.loads(C01_VALUE.read_text())
    assert cfg['new_root'] is None and 'r19_500k' not in cfg['roots']
    declared = cfg['status'] == 'ready'
    for name, host in zip(NAMES, ('ultra', 'mini')):
        spec = cfg['roots'][name]
        pin = spec['pin']['done_sha256']   # null in the template; the cycle-open commit fills each sealed digest
        assert spec == {'shards': f'value-data-r19-500k-{host}', 'declaration': 'value-data-r19-500k.json',
                        'host': host, 'pin': {'done_sha256': pin}}
        assert (isinstance(pin, str) and len(pin) == 64) if declared else pin is None
    assert {t: cfg['gate']['tests'][t]['roots'] for t in ('new_test', 'gs_table')} == {'new_test': NAMES,
                                                                                       'gs_table': NAMES}
    assert cfg['seeds'] == {n: R19['hosts'][n.rsplit('_', 1)[1]]['split'] for n in NAMES}
    head = json.loads(C01_HEAD.read_text())
    assert head['search_roots'] == {n: cfg['roots'][n] for n in NAMES}
    plan = json.loads((ROOT / 'experiments' / 'loop' / 'c01' / 'loop-c01-plan.json').read_text())
    assert 'datagen' not in plan['stages'] and 'datagen' not in plan['stages']['review_open']['covers']
    assert not (ROOT / 'experiments' / 'loop' / 'c01' / 'loop-c01-datagen.json').exists()
    argv = plan['stages']['train_head']['steps'][0]['jobs'][0]['argv']
    rank = plan['hosts']['ultra']['rank']
    assert argv[argv.index('--search-records') + 1] == [f'{rank}/value-data-r19-500k-ultra',
                                                        f'{rank}/value-data-r19-500k-mini']
    train = plan['stages']['train_value']['steps']
    assert [s['name'] for s in train] == ['prepare', 'train']
    assert '--pin-root' not in [a for a in train[1]['jobs'][0]['argv'] if isinstance(a, str)]
    argvs = [j['argv'] for s in plan['stages'].values() for st in s.get('steps', []) for j in st['jobs']]
    assert argvs and not any('datagen' in json.dumps(a) for a in argvs)   # no generation, pin or merge argument


def test_codex_reproduction_now_binds_and_inventories_both_hosts(tmp_path):
    from scripts import row_stream as rs
    dirs, hashes = _metadata_roots(tmp_path)
    cfg = _c01(hashes)
    roots = rs.bind_roots(cfg, tmp_path, NAMES, {})
    for name, host in zip(NAMES, ('ultra', 'mini')):
        r = roots[name]
        assert r.split == R19['hosts'][host]['split'] and r.kind == 'DONE.json' and r.seal == hashes[host]
        train = r.inventory('train')
        assert next(iter(train)) == (0, 'train-0000')        # both hosts start at train-0000: per-root stems
        lo, n = R19['hosts'][host]['split']['train']
        assert len(train) == n // R19['shard_games'] and train[(0, 'train-0000')] == [lo, lo + 999]
        assert len(r.inventory('test')) == R19['hosts'][host]['split']['test'][1] // R19['shard_games']
    # --pin-root binds the same digests (and a wrong one refuses)
    assert rs.bind_roots(cfg, tmp_path, NAMES, {n: hashes[n.rsplit('_', 1)[1]] for n in NAMES})
    with pytest.raises(ValueError, match='differs from --pin-root'):
        rs.bind_roots(cfg, tmp_path, NAMES, {'r19_500k_mini': hashes['ultra']})


def test_the_old_single_root_and_a_merged_json_still_refuse(tmp_path):
    from scripts import row_stream as rs
    dirs, hashes = _metadata_roots(tmp_path)
    one = {'roots': {'r19_500k': {'shards': 'value-data-r19-500k-ultra', 'declaration': 'value-data-r19-500k.json'}}}
    with pytest.raises(ValueError, match='declares per-host roots'):
        rs.bind_roots(one, tmp_path, ['r19_500k'], {})
    merged = tmp_path / 'merged'
    merged.mkdir()
    (merged / 'MERGED.json').write_text(json.dumps({'slices': [str(d) for d in dirs.values()],
                                                    'done_sha256': {str(d): hashes[h] for h, d in dirs.items()}}))
    as_merged = {'roots': {'r19_500k': {'shards': 'merged', 'declaration': 'value-data-r19-500k.json'}}}
    with pytest.raises(ValueError, match='declares per-host roots'):
        rs.bind_roots(as_merged, tmp_path, ['r19_500k'], {})
    as_host = {'roots': {'r19_500k_ultra': {'shards': 'merged', 'declaration': 'value-data-r19-500k.json',
                                            'host': 'ultra', 'pin': {'done_sha256': hashes['ultra']}}}}
    with pytest.raises(ValueError, match='one directory sealed by its own DONE.json'):
        rs.bind_roots(as_host, tmp_path, ['r19_500k_ultra'], {})


def test_a_wrong_host_split_refuses(tmp_path):
    from scripts import row_stream as rs
    dirs, _ = _metadata_roots(tmp_path)
    done = json.loads((dirs['mini'] / 'DONE.json').read_text())
    done['config']['split'] = R19['hosts']['ultra']['split']          # mini identity, ultra's blocks
    (dirs['mini'] / 'DONE.json').write_text(json.dumps(done))
    cfg = _c01({'ultra': rs.sha256_file(dirs['ultra'] / 'DONE.json'), 'mini': rs.sha256_file(dirs['mini'] / 'DONE.json')})
    with pytest.raises(ValueError, match=r"host mini \(differs on \['split'\]\)"):
        rs.bind_roots(cfg, tmp_path, NAMES, {})
    cfg['roots']['r19_500k_mini']['host'] = 'nowhere'
    with pytest.raises(ValueError, match='not one of'):
        rs.bind_roots(cfg, tmp_path, NAMES, {})


def test_swapped_host_roots_refuse(tmp_path):
    from scripts import row_stream as rs
    dirs, hashes = _metadata_roots(tmp_path)
    cfg = _c01(hashes)
    cfg['roots']['r19_500k_ultra']['shards'], cfg['roots']['r19_500k_mini']['shards'] = \
        cfg['roots']['r19_500k_mini']['shards'], cfg['roots']['r19_500k_ultra']['shards']
    cfg['roots']['r19_500k_ultra']['pin'], cfg['roots']['r19_500k_mini']['pin'] = \
        {'done_sha256': hashes['mini']}, {'done_sha256': hashes['ultra']}    # even with the digests following
    with pytest.raises(ValueError, match='not sealed by host ultra'):
        rs.bind_roots(cfg, tmp_path, NAMES, {})


def test_a_tampered_or_unpinned_done_refuses(tmp_path):
    from scripts import row_stream as rs
    dirs, hashes = _metadata_roots(tmp_path)
    cfg = _c01(hashes)
    done = json.loads((dirs['ultra'] / 'DONE.json').read_text())
    done['shards']['train-0001'] = '0' * 64
    (dirs['ultra'] / 'DONE.json').write_text(json.dumps(done))
    with pytest.raises(ValueError, match='differs from the declared pin'):
        rs.bind_roots(cfg, tmp_path, NAMES, {})
    cfg = _c01({**hashes, 'ultra': rs.sha256_file(dirs['ultra'] / 'DONE.json')})
    cfg['roots']['r19_500k_mini']['pin'] = {'done_sha256': None}
    with pytest.raises(ValueError, match='trains only with its DONE.json digest pinned'):
        rs.bind_roots(cfg, tmp_path, NAMES, {})
    done = json.loads((dirs['mini'] / 'DONE.json').read_text())
    done['identity']['host'] = 'ultra'                                   # a host identity that disagrees
    (dirs['mini'] / 'DONE.json').write_text(json.dumps(done))
    cfg['roots']['r19_500k_mini']['pin'] = {'done_sha256': rs.sha256_file(dirs['mini'] / 'DONE.json')}
    with pytest.raises(ValueError, match=r"not sealed by host mini \(\{'DONE.identity.host': 'ultra'\}\)"):
        rs.bind_roots(cfg, tmp_path, NAMES, {})


def test_a_duplicate_stem_within_one_root_refuses_but_not_across_roots(tmp_path):
    from scripts import row_stream as rs
    from scripts import search_head as sh
    dirs, hashes = _metadata_roots(tmp_path)
    with pytest.raises(ValueError, match='appears in two slices'):   # Codex's repro: both hosts as one root
        rs.Root('r19_500k', list(dirs.values()), {}, '', 'MERGED.json', True).inventory('train')
    with pytest.raises(ValueError, match='one directory sealed by its own DONE.json'):
        rs.bind_roots({'roots': {'both': {'shards': [str(d) for d in dirs.values()],
                                          'declaration': 'value-data-r19-500k.json', 'host': 'ultra'}}},
                      tmp_path, ['both'], {})
    for d in dirs.values():   # the search path: one root's slices may not repeat a stem
        done = json.loads((d / 'DONE.json').read_text())
        done['shard_files_sha256'] = {s: {'search.npz': rs.sha256_text(str(d) + s), 'search.jsonl.gz': 'x'}
                                      for s in done['shards']}
        (d / 'DONE.json').write_text(json.dumps(done))
    with pytest.raises(ValueError, match='also in slice'):
        sh.SearchRoot(list(dirs.values())).shards('train')
    sh.check_disjoint([sh.SearchRoot(d) for d in dirs.values()])        # two roots: train-0000 twice is fine


def test_overlapping_seeds_or_an_aliased_root_refuse(tmp_path):
    from scripts import row_stream as rs
    from tests import stream_synth
    dirs, decl = stream_synth.write_host_roots(tmp_path / 'runs', 'gen', hosts={'ultra': (6, 3), 'mini': (3, 3)},
                                               shard_games=3, rows_per_game=4, seed=1, lo=5000)
    other, odecl = stream_synth.write_root(tmp_path / 'runs', 'other', train_games=6, test_games=3, shard_games=3,
                                           rows_per_game=4, seed=9, lo=5006)   # 5006.. overlaps ultra's test block
    roots = {f'gen_{h}': {'shards': str(d), 'declaration': str(decl), 'host': h,
                          'pin': {'done_sha256': rs.sha256_file(d / 'DONE.json')}} for h, d in dirs.items()}
    cfg = {'roots': {**roots, 'other': {'shards': str(other[0]), 'declaration': str(odecl)}}}
    rs.bind_roots(cfg, '/', ['gen_ultra', 'gen_mini'], {})
    with pytest.raises(ValueError, match='seed block overlaps'):
        rs.bind_roots(cfg, '/', ['gen_ultra', 'gen_mini', 'other'], {})
    alias = tmp_path / 'runs' / 'gen-ultra-alias'
    os.symlink(dirs['ultra'], alias)
    cfg['roots']['again'] = dict(roots['gen_ultra'], shards=str(alias))
    with pytest.raises(ValueError, match='same directory'):
        rs.bind_roots(cfg, '/', ['gen_ultra', 'gen_mini', 'again'], {})
    decl_doc = json.loads(Path(decl).read_text())                       # a declaration whose host blocks overlap
    decl_doc['hosts']['mini']['split'] = decl_doc['hosts']['ultra']['split']
    Path(decl).write_text(json.dumps(decl_doc))
    with pytest.raises(ValueError, match=r"host mini \(differs on \['split'\]\)"):
        rs.bind_roots(cfg, '/', ['gen_ultra', 'gen_mini'], {})


def test_value_stream_and_search_head_train_on_two_host_roots(tmp_path):
    pytest.importorskip('torch')
    from scripts import row_stream as rs
    from scripts import search_head as sh
    from tests import stream_synth
    from scripts import value_arms as va
    dirs, decl = stream_synth.write_host_roots(
        tmp_path / 'runs', 'gen', hosts={'ultra': (12, 6), 'mini': (6, 3)}, shard_games=3, rows_per_game=8, seed=3,
        lo=5000, search={'decisions_per_game': 5, 'plans_per_decision': 5, 'teacher_share': .3})
    roots = {f'gen_{h}': {'shards': str(d), 'declaration': str(decl), 'host': h,
                          'pin': {'done_sha256': rs.sha256_file(d / 'DONE.json')}} for h, d in dirs.items()}
    cfg = json.loads(json.dumps(DECL))
    cfg.update(roots=roots, selection=list(roots), arms={'v': {'data': list(roots)}})
    cfg['common'].update(validation_games=3, batch=16, epochs=1)
    vpath = tmp_path / 'value.json'
    vpath.write_text(json.dumps(cfg))
    out = va.main(['--config', str(vpath), '--arm', 'v', '--runs', '/', '--out', str(tmp_path / 'value'),
                   '--device', 'cpu', '--stream', '--require-all-rows'])
    per = out['stream']['rows']
    assert per['gen_ultra']['rows_sealed'] == 12 * 8 and per['gen_mini']['rows_sealed'] == 6 * 8
    assert per['gen_ultra']['rows_validation'] == per['gen_mini']['rows_validation'] == 3 * 8   # per host block
    groups = [x for g in out['stream']['coverage'][0]['groups'] for x in g]
    assert {'gen_ultra/train-0000', 'gen_mini/train-0000'} <= set(groups) and len(groups) == 4 + 2
    head = {'arms': {'h': {'trunk': 'frozen', 'recipe': {'epochs': 1, 'validation_games': 3,
                                                         'decisions_per_step': 8}}}, 'search_roots': roots}
    hpath = tmp_path / 'head.json'
    hpath.write_text(json.dumps(head))
    base = ['--config', str(hpath), '--arm', 'h', '--runs', '/', '--trunk-run', str(tmp_path / 'value'),
            '--device', 'cpu']
    for wrong in ([str(dirs['ultra'])], [str(dirs['mini']), str(dirs['ultra'])]):
        with pytest.raises(ValueError, match='exactly the declared search_roots'):
            sh.main([*base, '--search-records', *wrong, '--out', str(tmp_path / 'bad')])
    h = sh.main([*base, '--search-records', str(dirs['ultra']), str(dirs['mini']), '--out', str(tmp_path / 'head')])
    assert [r['name'] for r in h['search_roots']] == list(roots)
    assert h['targets']['decisions'] == (12 + 6) * 5
    assert h['coverage'][0]['decisions'] == (9 + 3) * 5                   # each host holds out its own last 3 games
    g = sh.main(['--config', str(hpath), '--arm', 'h', '--gate', '--run', str(tmp_path / 'head'),
                 '--out', str(tmp_path / 'gate.json'), '--device', 'cpu'])
    assert g['search_agreement']['decisions'] + g['search_agreement']['prior_masked_decisions'] == (6 + 3) * 5


def _earlier_roots(runs, cfg, names):
    """Codex HOLD @3556ad97 repro: metadata of every non-host root of the arm, sealed with only its declared splits
    (t14a_v3 and catanrl_all_v3 are train-only)."""
    from scripts import row_stream as rs
    for name in names:
        spec = cfg['roots'][name]
        if 'host' in spec:
            continue
        decl = json.loads((ROOT / 'experiments' / spec['declaration']).read_text())
        d = Path(runs) / spec['shards']
        d.mkdir()
        shards = {s: rs.sha256_text(name + s) for split in decl['split'] for s in rs.expected_shards(decl, split)}
        for s in shards:
            (d / f'{s}.npz').touch()
        (d / 'DONE.json').write_text(json.dumps({'config': decl, 'shards': shards}))


def test_the_full_c01_arm_binds_including_train_only_roots(tmp_path):
    from scripts import row_stream as rs
    _, hashes = _metadata_roots(tmp_path)
    cfg = _c01(hashes)
    names = rs.arm_roots(cfg, cfg['arms']['loop_c01_value'])
    assert names == ['t13_v3', 't14a_v3', 't14b_v3', 'catanrl_v3', 'catanrl_all_v3', *NAMES]
    _earlier_roots(tmp_path, cfg, names)
    roots = rs.bind_roots(cfg, tmp_path, names, {})
    assert list(roots) == names
    for train_only in ('t14a_v3', 'catanrl_all_v3'):
        assert 'test' not in roots[train_only].split and roots[train_only].inventory('train')
        with pytest.raises(ValueError, match='declares no test split'):   # a gated test input fails closed
            roots[train_only].inventory('test')
    gated = ['t13_v3', 't14b_v3', *NAMES]                                 # the c01 gate's test roots all have tests
    assert all(rs.bind_roots(cfg, tmp_path, gated, {})[n].inventory('test') for n in gated)


def test_train_is_required_and_overlap_checks_cover_every_declared_split(tmp_path):
    from scripts import row_stream as rs
    _, hashes = _metadata_roots(tmp_path)
    cfg = _c01(hashes)
    names = rs.arm_roots(cfg, cfg['arms']['loop_c01_value'])
    _earlier_roots(tmp_path, cfg, names)
    done_path = tmp_path / cfg['roots']['t14a_v3']['shards'] / 'DONE.json'
    done = json.loads(done_path.read_text())
    lo, n = json.loads((ROOT / 'experiments' / 'value-data-v3-t14b.json').read_text())['split']['test']
    done['config'] = {**done['config'], 'split': {**done['config']['split'], 'test': [lo, 5000]}}
    done['shards']['test-0000'] = rs.sha256_text('t14a-test')
    (tmp_path / cfg['roots']['t14a_v3']['shards'] / 'test-0000.npz').touch()
    done_path.write_text(json.dumps(done))
    decl = tmp_path / 't14a-with-test.json'                           # a test split overlapping t14b's test block
    decl.write_text(json.dumps({**json.loads((ROOT / 'experiments' / 'value-data-v3-t14a.json').read_text()),
                                'split': done['config']['split']}))
    cfg['roots']['t14a_v3']['declaration'] = str(decl)
    with pytest.raises(ValueError, match='seed block overlaps'):
        rs.bind_roots(cfg, tmp_path, names, {})
    root = rs.Root('x', [tmp_path / cfg['roots']['t14a_v3']['shards']], {'test': [lo, 5000]}, '', 'DONE.json')
    with pytest.raises(ValueError, match='declares no train split'):
        rs.check_disjoint_roots({'x': root})
