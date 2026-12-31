"""Every rendered loop-c01 stage command, run as rendered, through the trainers' binding boundary.

Codex launch HOLD on fa319971 (board #1, issuecomment-7833393795): the rendered value-training CLI raised
``KeyError: 'seed'`` before binding any root, because the value declaration's ``common`` lacked the cycle seed. This
test renders cycle 1 (open and pins phases) as the cycle-open commit will (no datagen, both host roots pinned, the
init pinned by ``checkpoints/value-t16v3.meta.json``), fills the launch values the runner fills, and calls each
job's script ``main`` with exactly its argv. The host's rank directory is relocated to a temporary directory holding
metadata-only roots (empty shard placeholders), and ``row_stream.bind_roots`` runs for real, then stops the CLI. So
every rendered field a CLI reads before and at binding (seed, recipe, roots, pins, gate roots, search roots) must be
present and must bind; only the stage commands that do not bind roots (clone prep, screens) stop at their own entry.
"""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')

from scripts.loop import fake, render, runner

TAG = 'loop-c01'
EXPECT = {   # stage/step -> the script the rendered argv must run
    ('train_value', 'prepare'): 'prepare_screen_clone.py', ('train_value', 'train'): 'value_arms.py',
    ('gate_value', 'gate'): 'value_v3_gate.py', ('train_head', 'train'): 'train_tiles_policy.py',
    ('gate_head', 'gate'): 'train_tiles_policy.py', ('dev', 'prepare'): 'prepare_screen_clone.py',
    ('dev', 'screen'): 'screen_launch.py', ('heldout', 'screen'): 'screen_launch.py'}


class Bound(Exception):
    """Raised right after the real ``bind_roots`` returned: the CLI reached and passed its binding boundary."""

    def __init__(self, roots, args):
        super().__init__('bound')
        self.roots, self.call = roots, args


def _host_roots_helpers():
    spec = importlib.util.spec_from_file_location('thr', ROOT / 'tests' / 'test_host_roots.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _script(argv):
    i = next(i for i, a in enumerate(argv) if a.endswith('.py'))
    return Path(argv[i]).name, argv[i + 1:]


def _through_prepass(monkeypatch, rs, real_bind, bind, value_arms, argv):
    """Run the rendered value CLI past the real binding into the real Prepass visitor: init stubbed, and a scan shim
    that visits one two-row shard per arm root (row 0 fit, row 1 validation). Returns the visitor."""
    monkeypatch.setattr(rs, 'bind_roots', real_bind)
    monkeypatch.setattr(value_arms, 'init_net', lambda *a, **k: (None, {'stub': True}, None))

    def scan(cfg, roots, names, selection, visit=None, **kw):
        for name in names:
            lo = roots[name].split['train'][0]
            arrays = {'x': np.zeros((2, 1797), np.float16), 'y': np.array([0, 1], np.uint8),
                      'game': np.array([lo, lo + 1]), 'digest': 'd'}
            visit(rs.ShardPlan(name, (0, 'train-0000'), 2, np.array([False, True]), np.array([True, False]), 0, 0, 'd'),
                  arrays)
        raise Bound(None, visit)
    monkeypatch.setattr(rs, 'scan', scan)
    try:
        with pytest.raises(Bound) as b:
            value_arms.main(argv)
    finally:
        monkeypatch.setattr(rs, 'bind_roots', bind)
    return b.value.call


@pytest.fixture
def rendered(tmp_path):
    """(tree, plan, value cfg path, head cfg path, runs dir, DONE digests by root) for cycle 1 as it will launch."""
    thr = _host_roots_helpers()
    runs = tmp_path / 'runs'
    runs.mkdir()
    _, hashes = thr._metadata_roots(runs)
    params = fake.fake_params(ROOT, 1, None, datagen=False)
    meta = json.loads((ROOT / 'checkpoints' / 'value-t16v3.meta.json').read_text())
    params['train']['init']['pt_sha256'] = meta['pt_sha256']             # Codex's reproduction value
    for host in ('ultra', 'mini'):
        params['train']['roots'][f'r19_500k_{host}']['pin'] = {'done_sha256': hashes[host]}
    names = list(params['train']['roots'])
    thr._earlier_roots(runs, {'roots': params['train']['roots']}, names)
    seals = {n: runner.sha256_bytes((runs / params['train']['roots'][n]['shards'] / 'DONE.json').read_bytes())
             for n in names}
    tree = tmp_path / 'tree'
    shutil.copytree(ROOT / render.LOOP_DIR, tree / render.LOOP_DIR, ignore=shutil.ignore_patterns('c[0-9][0-9]'))
    shutil.copyfile(ROOT / 'experiments' / 'value-data-r19-500k.json', tree / 'experiments' / 'value-data-r19-500k.json')
    (tree / render.GS_ACCEL_QUALIFIED).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / render.GS_ACCEL_QUALIFIED, tree / render.GS_ACCEL_QUALIFIED)
    pins = {'composition': {'value': True, 'head': False}, 'head': None, 'artifacts': {},
            'value': {'stem': f'checkpoints/{TAG}-value', 'train_seal_sha256': 'x'}}
    params['pins'] = pins
    (tree / render.params_path(1)).write_text(json.dumps(params, indent=1) + '\n')
    render.write(tree, render.render(tree, 1, 'open'))
    render.write(tree, render.render(tree, 1, 'pins'))
    plan = json.loads((tree / render.out_name(1, 'plan')).read_text())
    return tree, plan, params, runs, seals


def _jobs(tree, plan, params, runs):
    """(stage, step, script, argv) of every rendered job, launch values filled, rank dir and config paths relocated."""
    host = params['hosts']['ultra']
    moves = {host['rank']: str(runs), host['clone_root']: str(runs.parent / 'clones'),
             host['artifact_source']: str(runs.parent / 'artifacts')}
    run = {'head': 'a' * 40, 'pr': 101, 'main': 'f' * 40, 'contract': '0' * 16, 'attempt': 1,
           'train_value_attempt': 1, 'train_head_attempt': 1, 'log_dir': str(runs / 'logs'), 'events': 'events'}
    out = []
    for stage, spec in plan['stages'].items():
        for step in spec.get('steps', []):
            for job in step['jobs']:
                argv = runner.flatten(runner.fill_run(job['argv'], run))
                for old, new in moves.items():
                    argv = [a.replace(old, new) for a in argv]
                argv = [str(tree / a) if a.startswith('experiments/loop/') else a for a in argv]
                script, rest = _script(argv)
                if script == 'cython_run.py':
                    script, rest = _script(rest[rest.index('--') + 1:])
                out.append((stage, step['name'], script, rest))
    return out


def test_every_rendered_c01_command_reaches_its_boundary(rendered, monkeypatch):
    tree, plan, params, runs, seals = rendered
    from scripts import prepare_screen_clone
    from scripts import row_stream as rs
    from scripts import screen_launch
    from scripts import search_head
    from scripts import value_arms
    from scripts import value_stream_gate
    from scripts import value_v3_gate
    real_bind = rs.bind_roots

    def bind(cfg, where, names, pins):
        raise Bound(real_bind(cfg, where, names, pins), (cfg, Path(where), list(names), dict(pins)))

    monkeypatch.setattr(rs, 'bind_roots', bind)
    monkeypatch.setattr(prepare_screen_clone, 'prepare', lambda clone, source, config, ref, externals_source=None:
                        (_ for _ in ()).throw(Bound(None, (clone, source, config, ref, externals_source))))
    monkeypatch.setattr(screen_launch, 'cmd_run', lambda args: (_ for _ in ()).throw(Bound(None, args)))
    value = json.loads((tree / render.out_name(1, 'value')).read_text())
    head = json.loads((tree / render.out_name(1, 'head')).read_text())
    arm_roots = rs.arm_roots(value, value['arms'][params['train']['value_arm']])
    cycle = params['train']['cycle_roots']

    class Net:
        def to(self, device):
            return self

    jobs = _jobs(tree, plan, params, runs)
    assert {(s, st): sc for s, st, sc, _ in jobs} == EXPECT
    for stage, step, script, argv in jobs:
        where = f'{stage}/{step} ({script})'
        if script == 'prepare_screen_clone.py':
            with pytest.raises(Bound) as b:
                prepare_screen_clone.main(argv)
            assert Path(b.value.call[2]).is_file(), where             # --config names a rendered declaration
            continue
        if script == 'screen_launch.py':
            with pytest.raises(Bound) as b:
                screen_launch.main(argv)
            assert Path(b.value.call.config).is_file() and b.value.call.pr == 101, where
            continue
        if script == 'value_arms.py':
            with pytest.raises(Bound) as b:
                value_arms.main(argv)
            assert b.value.call[2] == arm_roots and len(arm_roots) == 7, where
            pre = _through_prepass(monkeypatch, rs, real_bind, bind, value_arms, argv)
            got = np.concatenate(pre.val['root'])   # Codex HOLD @d24e6e78: KeyError('selection') was raised here
            assert set(got) == set(value['selection']) == set(cycle) and len(got) == len(cycle), where
            assert np.concatenate(pre.val['y']).tolist() == [1] * len(cycle), where
        elif script == 'value_v3_gate.py':
            recorded = {n: {'seal_sha256': seals[n]} for n in arm_roots}
            monkeypatch.setattr(value_stream_gate, 'load_candidate',
                                lambda torch_, cfg, arm, run, smoke, rec=recorded: ({'encoder': 'v3', 'train': rec}, 'sha'))
            monkeypatch.setattr(value_arms, 'load_init', lambda torch_, cfg, runs_: {'encoder': 'v3'})
            monkeypatch.setattr(value_stream_gate, 'build_net', lambda torch_, saved: Net())
            with pytest.raises(Bound) as b:
                value_v3_gate.main(argv)
            gated = [r for t in value['gate']['tests'].values() for r in t['roots']]
            assert sorted(b.value.call[2]) == sorted(set(gated)) and set(cycle) <= set(b.value.call[2]), where
            assert b.value.call[3] == {n: seals[n] for n in b.value.call[2]}, where
        elif script == 'train_tiles_policy.py' and '--gate' not in argv:
            with pytest.raises(Bound) as b:
                search_head.main(argv)
            assert b.value.call[2] == cycle and b.value.call[1] == runs, where
            assert b.value.call[0] == {'roots': head['search_roots']}
        else:   # head gate: a finished head run under the rendered declaration, then the same binding
            run_dir = Path(argv[argv.index('--run') + 1])
            run_dir.mkdir(parents=True, exist_ok=True)
            arm = params['train']['head_arm']
            blob = {'kind': 'search-head', 'arm': arm, 'config': head, 'smoke': False, 'runs': str(runs),
                    'trunk': {'run': 'trunk', 'arm': 'v', 'smoke': False},
                    'search_roots': [{'name': n, 'path': str(runs / head['search_roots'][n]['shards'])} for n in cycle]}
            torch.save(blob, run_dir / f'{arm}.pt')
            (run_dir / f'{arm}-train.json').write_text(json.dumps({'model_sha256': rs.sha256_file(run_dir / f'{arm}.pt')}))
            monkeypatch.setattr(search_head, 'Trunk', lambda *a, **k: type('T', (), {'saved': {}})())
            with pytest.raises(Bound) as b:
                search_head.main(argv)
            assert b.value.call[2] == cycle, where
        roots = b.value.roots
        assert all(roots[n].pinned or roots[n].seal == seals[n] for n in roots), where
        for n in set(cycle) & set(roots):
            assert next(iter(roots[n].inventory('train'))) == (0, 'train-0000'), where


def test_value_training_reads_the_cycle_seed_and_declared_recipe(rendered):
    """The HOLD's field, explicitly: ``common.seed`` is train.seed and the trainers' recipe keys are all present."""
    tree, _, params, _, _ = rendered
    value = json.loads((tree / render.out_name(1, 'value')).read_text())
    common = value['common']
    assert common['seed'] == params['train']['seed'] == 0
    for key in ('seed', 'epochs', 'batch', 'learning_rate', 'weight_decay', 'schedule', 'warmup_fraction',
                'validation_games', 'optimizer'):
        assert key in common, key
    head = json.loads((tree / render.out_name(1, 'head')).read_text())
    assert head['arms'][params['train']['head_arm']]['recipe']['seed'] == 0


def test_conflicting_seed_sources_refuse(rendered):
    from scripts.loop.common import LoopError
    tree, _, params, _, _ = rendered
    for key in ('recipe', 'head_recipe'):
        bad = json.loads(json.dumps(params))
        bad['train'][key]['seed'] = 1
        (tree / render.params_path(1)).write_text(json.dumps(bad, indent=1) + '\n')
        with pytest.raises(LoopError, match=f'train.{key}.seed conflicts with train.seed'):
            render.render(tree, 1, 'open')
    bad = json.loads(json.dumps(params))
    bad['train']['seed'] = '0'
    (tree / render.params_path(1)).write_text(json.dumps(bad, indent=1) + '\n')
    with pytest.raises(LoopError, match='train.seed must be a non-negative integer'):
        render.render(tree, 1, 'open')


def test_the_rendered_value_cli_streams_the_declared_window_and_every_row(rendered):
    tree, plan, params, runs, _ = rendered
    argv = next(a for s, st, _, a in _jobs(tree, plan, params, runs) if (s, st) == ('train_value', 'train'))
    assert argv[argv.index('--buffer-rows') + 1] == str(params['train']['stream_window_rows'])
    assert '--require-all-rows' in argv and '--stream' in argv


def test_dev_preparation_takes_goodsettler_from_the_artifact_source(rendered, monkeypatch):
    """Codex board issuecomment-7840851325, two stages in temp dirs: the open clone is prepared for the value config
    (no GoodSettler), then the pins clone --from it for DEV, whose accel GoodSettler home and qualified build must come
    --externals-from the artifact source; both rendered prepare commands run through the real prepare()."""
    import hashlib
    from scripts import prepare_screen_clone as psc
    tree, plan, params, runs, _ = rendered
    dev_path = tree / render.out_name(1, 'dev')
    dev = json.loads(dev_path.read_text())
    qual = json.loads((ROOT / render.GS_ACCEL_QUALIFIED).read_text())['qualified'][0]
    assert dev['goodsettler_accel_runtime'] == {'binary_sha256': qual['binary_sha256'],
                                                'source_sha256': qual['accel_source_sha256']}
    assert psc.uses_goodsettler(dev) and psc.uses_goodsettler_accel(dev)          # the accel spec is recognized
    value = json.loads((tree / render.out_name(1, 'value')).read_text())
    assert not psc.uses_goodsettler(value)
    # a stand-in build: the test's own binary bytes, qualified in each clone's record (the real digest is checked above)
    binary, cpp = b'fake accel binary', b'// fake accel source'
    b_sha, c_sha = hashlib.sha256(binary).hexdigest(), hashlib.sha256(cpp).hexdigest()
    dev['goodsettler_accel_runtime'] = {'binary_sha256': b_sha, 'source_sha256': c_sha}
    dev_path.write_text(json.dumps(dev))
    art = runs.parent / 'artifacts'
    for name in ('openhex', 'catanrl', 'catanrl-openhex-v1', 'catanrl-openhex-v2', 'good-settler'):
        (art / 'runs/external' / name).mkdir(parents=True)
    build = art / psc.ACCEL_BUILD
    build.mkdir(parents=True)
    lib = 'libgoodsettler_accel.dylib' if sys.platform == 'darwin' else 'libgoodsettler_accel.so'
    (build / lib).write_bytes(binary)
    (build / 'build.json').write_text(json.dumps({'binary_sha256': b_sha, 'source_sha256': c_sha}))

    def ensure_clone(clone, ref, source):
        (clone / 'tools/openhex').mkdir(parents=True, exist_ok=True)
        (clone / 'tools/openhex/goodsettler_accel.cpp').write_bytes(cpp)
        (clone / psc.ACCEL_QUALIFIED).write_text(json.dumps({'qualified': [
            {'binary_sha256': b_sha, 'accel_source_sha256': c_sha, 'verdict': 'PASS'}]}))
        return ref
    monkeypatch.setattr(psc, 'ensure_clone', ensure_clone)
    monkeypatch.setattr(psc, 'git', lambda *a: '')
    monkeypatch.setattr(psc, 'checkpoints', lambda *a: {})
    monkeypatch.setattr(psc, 'critics', lambda *a: {})
    monkeypatch.setattr(psc, 'identities', lambda *a: {})
    jobs = {(s, st): argv for s, st, _, argv in _jobs(tree, plan, params, runs)}
    open_argv, dev_argv = jobs[('train_value', 'prepare')], jobs[('dev', 'prepare')]
    assert psc.main(open_argv) == 0
    open_clone = Path(open_argv[0])
    assert not (open_clone / 'runs/external/good-settler').exists()             # stage 1 needs no GoodSettler
    old = [a for i, a in enumerate(dev_argv) if a != '--externals-from' and dev_argv[i - 1] != '--externals-from']
    assert psc.main(old) == 1                                                    # the old argv: GS home missing
    assert psc.main(dev_argv) == 0
    manifest = json.loads((Path(dev_argv[0]) / 'runs/screen-clone/manifest.json').read_text())
    assert manifest['goodsettler'] and manifest['externals_source'] == str(art)
    assert manifest['externals']['runs/external/good-settler']['target'] == str((art / 'runs/external/good-settler').resolve())
    assert manifest['goodsettler_accel']['binary_sha256'] == b_sha
    (build / lib).write_bytes(b'another binary')                                 # an unqualified build refuses
    with pytest.raises(psc.PrepareError, match='not the declared qualified build'):
        psc.accel_build(Path(dev_argv[0]), None, dev)
