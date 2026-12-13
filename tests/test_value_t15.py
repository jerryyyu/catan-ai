"""value-t15: the t12s recipe on every native root through T14; T14 sealed at its crash (t14a) and completed (t14b)."""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from catan_ai.experiments import source_files  # noqa: E402
from catan_ai.parameter_planner import DEFAULT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
EXP = ROOT / 'experiments'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_t15_is_the_t12s_recipe_on_every_native_root():
    import value_arms as va
    import value_arms_gate as g
    from catan_ai import value_arms_serving as vas
    t12, t15 = _load('value-t12.json'), _load('value-t15.json')
    for arm in t15['arms']:
        va.arm_spec(t15, arm)
    assert t15['common'] == t12['common']
    assert t15['arms']['t15s']['data'] == t12['arms']['t12s']['data'] + ['t10', 't14a', 't14b'] == t15['selection']
    assert all(t15['roots'][r] == t12['roots'][r] for r in t12['roots'])
    assert t15['arms']['t15a']['init_from'] == 'reference'
    assert t15['arms']['t15a']['common'] == t12['arms']['t12a']['common']
    assert not any('catanrl' in json.dumps(root) for root in t15['roots'].values())
    for root in t15['roots'].values():
        assert (EXP / root['declaration']).exists()
    # the reference is the served t12s
    assert t15['reference']['pt_sha256'] == vas.T12_ARMS['t12s']
    assert t15['reference']['npz_sha256'] == vas.RELEASE_NPZ['t12s']
    # gate: non-inferior on the old tests, positive on T14's
    assert t15['gate']['tests'] == {'original': -0.005, 'onpolicy': -0.005, 't13': -0.005, 't10': -0.005, 't14b': 0.0}
    parts = {k: {'lcb_1pct': 0.001} for k in t15['gate']['tests']}
    xe = {'eligible_for_next_gate': True, 'pick_minus_served': 0.0}
    checks, passed = g.verdict('t15s', t15['gate'], parts, xe, {'pick_minus_served': 0.0}, [])
    assert passed and set(checks) == {f'{r}_auc' for r in parts} | {'xeval', 't14b_gain'}
    parts['t13'] = {'lcb_1pct': -0.004}
    assert g.verdict('t15a', t15['gate'], parts, xe, {'pick_minus_served': 0.0}, [])[1]
    parts['t14b'] = {'lcb_1pct': 0.0}
    checks, passed = g.verdict('t15a', t15['gate'], parts, xe, {'pick_minus_served': 0.0}, [])
    assert checks['t14b_gain'] is False and passed is False


def test_t14a_and_t14b_partition_t14_and_keep_its_test_block():
    import direct_shards
    import train_value_v2
    t14, a, b = _load('value-data-t14.json'), _load('value-data-t14a.json'), _load('value-data-t14b.json')
    lo, n = t14['seeds']
    assert a['seeds'] == [lo, 50000] and b['seeds'] == [lo + 50000, n - 50000]
    assert a['split'] == {'train': [lo, 50000]}
    assert b['split']['test'] == t14['split']['test']
    assert b['split']['train'] == [lo + 50000, t14['split']['train'][1] - 50000]
    for key in ('point', 'stride', 'shard_games', 'max_turns', 'action_record_schema'):
        assert a[key] == b[key] == t14[key], key
    for key in ('policy_options', 'exploration', 'decision_rate', 'candidates', 'playouts', 'value_points', 'workers'):
        assert b[key] == t14[key], key
    assert a['policy'] == b['selected_policy'] == 'planner_pv2_tiles_p1et_t12dev_explore'
    joint = _load('joint-172-t14.json')  # what Codex's T14 reader already pins
    assert {f'{k}.json': v for k, v in a['partial_of']['sidecar_sha256'].items()} == joint['sidecars']
    assert a['partial_of']['bot_identity'] == joint['bot_identity']
    assert sorted(train_value_v2.expected_shards(a, 'train')) == sorted(a['partial_of']['sidecar_sha256'])
    # T14b is producible only once its status is ready (flipped 2026-12-13); the gate still refuses predeclared
    assert b['status'] == 'ready'
    with pytest.raises(ValueError, match="not 'ready'"):
        direct_shards.build_effective_config({**b, 'status': 'predeclared'})
    made = direct_shards.build_effective_config({**b, 'status': 'ready'})
    assert made['policy'] == b['selected_policy']
    assert all(made.get(k) == b.get(k) for k in train_value_v2.DATA_KEYS)
    launcher = (ROOT / 'scripts' / 'launch_t14.sh').read_text()
    assert 'CONFIG=experiments/value-data-t14b.json; OUT=$RANK/runs/value-data-t14b-shards' in launcher


@pytest.fixture
def temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _crashed_run(tmp_path):
    """A tiny direct_shards run whose DONE.json and test shard never got written (as T14's crash left it)."""
    import direct_shards
    decl = {'name': 'tiny', 'producer': 'scripts/direct_shards.py', 'policy': 'planner_offer_accept',
            'max_turns': 1000, 'point': 'end_turn', 'stride': 3, 'shard_games': 2,
            'split': {'train': [170, 4], 'test': [174, 2]}}
    (tmp_path / 'tiny.json').write_text(json.dumps(decl))
    runs = tmp_path / 'runs'
    direct_shards.main(['--config', str(tmp_path / 'tiny.json'), '--output', str(runs / 'tiny-shards'), '--workers', '1'])
    for path in [runs / 'tiny-shards' / 'DONE.json', *(runs / 'tiny-shards').glob('test-*')]:
        path.unlink()
    meta = json.loads((runs / 'tiny-shards' / 'train-0000.json').read_text())
    import seal_partial_shards as sp
    partial = {'name': 'tiny-a', 'producer': 'scripts/direct_shards.py', 'policy': 'planner_offer_accept',
               'max_turns': 1000, 'point': 'end_turn', 'stride': 3, 'shard_games': 2,
               'split': {'train': [170, 4]}, 'action_record_schema': direct_shards.ACTION_RECORD_SCHEMA,
               'partial_of': {'shards': 'tiny-shards', 'bot_identity': meta['bot_identity'],
                              'sidecar_sha256': {s: sp.file_sha256(runs / 'tiny-shards' / f'{s}.json')
                                                 for s in ('train-0000', 'train-0001')}}}
    (tmp_path / 'tiny-a.json').write_text(json.dumps(partial))
    return runs, tmp_path / 'tiny-a.json', partial


def test_sealed_partial_root_is_admitted_by_value_arms(tmp_path, temp_checkpoint):
    import seal_partial_shards as sp
    import train_value_v2
    import value_arms as va
    runs, config, partial = _crashed_run(tmp_path)
    before = sorted(p.name for p in (runs / 'tiny-shards').iterdir())
    out, done = sp.seal(config, runs)
    assert sorted(p.name for p in (runs / 'tiny-shards').iterdir()) == before  # the source is never written
    assert done['sealed_after_the_fact'] and done['config'] == partial and len(done['shards']) == 2
    cfg = _load('value-t15.json')
    cfg['roots'] = {'t14a': {'shards': str(out), 'declaration': str(config)}}
    cfg['selection'] = ['t14a']
    cfg['common'] = dict(cfg['common'], validation_games=1)
    cfg['arms'] = {'t15s': dict(cfg['arms']['t15s'], data=['t14a'])}
    common, spec = va.arm_spec(cfg, 't15s')
    roots = va.check_roots(cfg, '/', spec['data'])
    (x, y, phase, weight, val, select), ident = va.load(cfg, spec, roots, None, common['seed'])
    assert len(y) == train_value_v2.shard_rows(out, 'train') == done['rows'] > 0 and val.any() and not val.all()
    va.check_training(cfg, 't15s', {'train': ident}, '/')
    with pytest.raises(FileExistsError):
        sp.seal(config, runs)


def test_seal_refuses_a_shard_that_differs_from_its_pin(tmp_path, temp_checkpoint):
    import seal_partial_shards as sp
    runs, config, partial = _crashed_run(tmp_path)
    partial['partial_of']['sidecar_sha256']['train-0001'] = '0' * 64
    config.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match='train-0001: sidecar differs from its pin'):
        sp.seal(config, runs)
    assert not (runs / 'tiny-a-shards').exists()
    partial['split'] = {'train': [170, 2]}
    config.write_text(json.dumps(partial))
    with pytest.raises(ValueError, match='pin exactly'):
        sp.seal(config, runs)


# ---- T14b precision (Codex HOLD on #397): float32 on Accelerate for T14b only, qualified, bound, fail closed ----
def _t14b_ready():
    return {**_load('value-data-t14b.json'), 'status': 'ready'}


def test_only_t14b_declares_float32_accelerate():
    b = _load('value-data-t14b.json')
    assert b['tiles_dtype'] == 'float32' and b['tiles_accel'] is True
    assert b['qualification']['games'] == 16 and b['qualification']['seed'] < 1_000_000  # scratch, below data blocks
    for name in ('value-data-t14.json', 'value-data-t14a.json', 'value-data-t13.json'):
        assert 'tiles_dtype' not in _load(name) and 'tiles_accel' not in _load(name)
    text = (ROOT / 'scripts' / 'launch_t14.sh').read_text()
    block = text[text.index('if [[ ${T14_PART:-} == b ]]'):text.index('elif [[ -n ${T14_PART:-} ]]')]
    assert 'export CATAN_TILES_ACCEL=1' in block and text.count('export CATAN_TILES_ACCEL=1') == 1
    assert text.index('unset CATAN_PARAMETER_MODEL CATAN_MODEL_PATH CATAN_TILES_ACCEL') < text.index(block)
    assert 'QUALIFY=(--qualify 16)' in block and 'RECEIPT=$RANK/runs/value-data-t14b-preflight.json' in block
    assert 'TRACE=$(env -u CATAN_TILES_ACCEL "$PY" scripts/cython_run.py -- "$PY" scripts/trace_hash.py' in text
    assert '(set -o noclobber; printf' in text
    # Codex HOLD on #408: b defaults to its declared launch_workers and records the effective count before any game
    assert b['launch_workers'] == 22 and b['workers'] == _load('value-data-t14.json')['workers'] == 30
    assert 'WORKERS=${T14_WORKERS:-22}' in block and 'WORKERS=${T14_WORKERS:-30}' in text[:text.index(block)]
    assert 'RUNREC=$RANK/runs/value-data-t14b-run.json' in block
    assert text.index('"effective_workers": %d') < text.index('scripts/direct_shards.py --config')


@pytest.mark.parametrize('environ', [{}, {'CATAN_TILES_ACCEL': '0'}])
def test_t14b_preflight_refuses_missing_acceleration(environ):
    import t14_preflight
    with pytest.raises(SystemExit, match='CATAN_TILES_ACCEL=1 is not set'):
        t14_preflight.check(_t14b_ready(), environ=environ)
    with pytest.raises(SystemExit, match='CATAN_TILES_ACCEL=1 is not set'):
        t14_preflight.qualify(_t14b_ready(), 2, environ=environ, trace=lambda *a: ['x', 'x'])


def test_t14b_preflight_takes_the_flag_and_legacy_still_refuses_it():
    import t14_preflight
    with pytest.raises(SystemExit, match="not 'ready'"):  # past the flag check, stopped by the status
        t14_preflight.check({**_load('value-data-t14b.json'), 'status': 'predeclared'}, environ={'CATAN_TILES_ACCEL': '1'})
    legacy = {**_load('value-data-t14.json'), 'status': 'ready',
              'selected_policy': 'planner_pv2_tiles_p1et_t12dev_explore'}
    with pytest.raises(SystemExit, match='refusing: CATAN_TILES_ACCEL=1 is set'):
        t14_preflight.check(legacy, environ={'CATAN_TILES_ACCEL': '1'})
    for half in ({**_t14b_ready(), 'tiles_dtype': 'float64'}, {**legacy, 'tiles_dtype': 'float32'}):
        with pytest.raises(SystemExit, match='declared together'):
            t14_preflight.check(half, environ={'CATAN_TILES_ACCEL': '1'})


class _Net:
    def __init__(self, dtype, native):
        self.dtype_name, self._native_engine = dtype, (object() if native else None)


class _Bot:
    def __init__(self, dtype, native, setup_native=None):
        self.net = _Net(dtype, native)
        self.setup_net = _Net(dtype, native if setup_native is None else setup_native)


@pytest.mark.parametrize('bot', [_Bot('float64', False), _Bot('float32', False), _Bot('float32', True, False)])
def test_t14b_preflight_refuses_nets_not_float32_on_accelerate(monkeypatch, bot):
    import catan_ai.bots
    import t14_preflight
    monkeypatch.setattr(catan_ai.bots, 'make_policy', lambda name, seed: bot)
    with pytest.raises(SystemExit, match='refusing: loaded nets run'):
        t14_preflight.accel_identity('planner_pv2_tiles_p1et_t12dev_explore')


def test_t14b_preflight_refuses_an_inactive_kernel(monkeypatch):
    import catan_ai.bots
    import catan_ai.tiles_value
    import t14_preflight
    monkeypatch.setattr(catan_ai.bots, 'make_policy', lambda name, seed: _Bot('float32', True))
    monkeypatch.setattr(catan_ai.tiles_value, 'native_accel_binary', lambda: None)
    with pytest.raises(SystemExit, match='Accelerate kernel is not active'):
        t14_preflight.accel_identity('planner_pv2_tiles_p1et_t12dev_explore')


def test_t14b_qualification_is_a_matched_float64_control():
    import t14_preflight
    seen = []

    def trace(policy, seed, games, dtype):
        seen.append((policy, seed, games, dtype))
        return [f'g{i}' for i in range(games)]
    env = {'CATAN_TILES_ACCEL': '1'}
    out = t14_preflight.qualify(_t14b_ready(), 3, environ=env, trace=trace)
    assert out['pass'] and out['differing_seeds'] == [] and out['float64_sha256'] == out['float32_sha256']
    policy = 'planner_pv2_tiles_p1et_t12dev_explore'
    assert seen == [(policy, 910000, 3, 'float64'), (policy, 910000, 3, 'float32')]

    def drift(policy, seed, games, dtype):
        return ['a', 'b' if dtype == 'float64' else 'c', 'd']
    with pytest.raises(SystemExit, match=r'differ from float64 on seeds \[910001\]'):
        t14_preflight.qualify(_t14b_ready(), 3, environ=env, trace=drift)
    with pytest.raises(SystemExit, match='for a tiles_accel declaration'):
        t14_preflight.qualify(_load('value-data-t14a.json'), 3, environ=env, trace=trace)
