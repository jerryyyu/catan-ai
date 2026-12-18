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
sys.path.insert(0, str(ROOT / 'scripts'))
np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')

from loop import fake, render, runner  # noqa: E402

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
    rank = params['hosts']['ultra']['rank']
    run = {'head': 'a' * 40, 'pr': 101, 'main': 'f' * 40, 'contract': '0' * 16, 'attempt': 1,
           'train_value_attempt': 1, 'train_head_attempt': 1, 'log_dir': str(runs / 'logs'), 'events': 'events'}
    out = []
    for stage, spec in plan['stages'].items():
        for step in spec.get('steps', []):
            for job in step['jobs']:
                argv = runner.flatten(runner.fill_run(job['argv'], run))
                argv = [a.replace(rank, str(runs)) for a in argv]
                argv = [str(tree / a) if a.startswith('experiments/loop/') else a for a in argv]
                script, rest = _script(argv)
                if script == 'cython_run.py':
                    script, rest = _script(rest[rest.index('--') + 1:])
                out.append((stage, step['name'], script, rest))
    return out


def test_every_rendered_c01_command_reaches_its_boundary(rendered, monkeypatch):
    tree, plan, params, runs, seals = rendered
    import prepare_screen_clone
    import row_stream as rs
    import screen_launch
    import search_head
    import value_arms
    import value_stream_gate
    import value_v3_gate
    real_bind = rs.bind_roots

    def bind(cfg, where, names, pins):
        raise Bound(real_bind(cfg, where, names, pins), (cfg, Path(where), list(names), dict(pins)))

    monkeypatch.setattr(rs, 'bind_roots', bind)
    seen = {}
    monkeypatch.setattr(prepare_screen_clone, 'prepare', lambda clone, source, config, ref: seen.setdefault(
        'prepare', []).append(config) or (_ for _ in ()).throw(Bound(None, (clone, source, config, ref))))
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
    from loop.common import LoopError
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
