"""T13 data: planner_pv2_tiles_va_p1_explore and the direct_shards move records (experiments/value-data-t13.json)."""
import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from catan_ai.experiments import source_files  # noqa: E402
from catan_ai.parameter_planner import DEFAULT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import _worker_env  # noqa: E402
import direct_shards  # noqa: E402
import train_value_v2  # noqa: E402
from catan_ai import value_arms_serving as vas  # noqa: E402

WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
POLICY = 'planner_pv2_tiles_va_p1_explore'
PRE_RECORD_PRODUCER = '5c64b94'  # scripts/direct_shards.py as merged in #88, before move records


def _python_engine():
    from catan_ai.engine import BACKEND
    return BACKEND == 'python'


needs_served = pytest.mark.skipif(not WEIGHTS, reason='local weights absent')


def _play(policy, seed, max_turns=1000, watch=None):
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(list('abcd'), seed)
    bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    trace, eligible = [], 0
    while game.winner is None and game.turn < max_turns:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        legal = view.legal_actions(s)
        if view.phase == 'actions' and any(a['type'] == 'end_turn' for a in legal) \
                and any(a['type'] in vas.ExploreEndTurnPlanner.BUILDS for a in legal):
            eligible += 1
        a = bots[s].choose(view, s)
        if watch:
            watch(game, view, s, a)
        trace.append((s, json.dumps(a, sort_keys=True)))
        game.apply(s, a)
    return trace, eligible, sum(getattr(b, 'explored', 0) for b in bots), game.winner


def test_p1_explore_composes_the_existing_planners():
    mro = vas.ExploreP1Planner.__mro__
    assert mro[1:3] == (vas.ExploreEndTurnPlanner, vas.PlacementValuePlanner)
    assert vas.ExploreP1Planner.__dict__.keys() <= {'__module__', '__doc__', '__qualname__', '__firstlineno__',
                                                     '__static_attributes__'}


@needs_served
def test_p1_explore_setup_settlements_are_p1s():
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai.bots import make_policy
    from catan_ai.observation import Observation
    checked = []

    def watch(game, view, seat, action):
        if view.phase == 'setup_settlement':
            p1 = make_policy('planner_pv2_tiles_va_p1', 0)
            assert action == p1.choose(Observation.for_policy(game, seat, p1), seat)
            checked.append(seat)

    for seed in (4500000, 4500001):
        _play(POLICY, seed, max_turns=1, watch=watch)
    assert len(checked) == 16  # two settlements per seat, two games


@needs_served
def test_p1_explore_fires_at_the_declared_rate(monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    assert vas.EXPLORE_END_TURN_RATE == 0.05
    eligible = explored = 0
    for seed in range(4500000, 4500008):
        _, e, x, _ = _play(POLICY, seed)
        eligible, explored = eligible + e, explored + x
    # seeded binomial(eligible, .05): within 3 sd of its mean
    mean, sd = .05 * eligible, (.05 * .95 * eligible) ** .5
    assert eligible >= 100 and mean - 3 * sd <= explored <= mean + 3 * sd, (eligible, explored)
    monkeypatch.setattr(vas, 'EXPLORE_END_TURN_RATE', 1.0)
    _, e, x, _ = _play(POLICY, 4500000)
    assert e > 0 and x == e  # every eligible decision explores at rate 1


@needs_served
def test_p1_explore_off_is_p1_action_for_action(monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    for seed in (4500000, 4500003):
        p1 = _play('planner_pv2_tiles_va_p1', seed)
        monkeypatch.setattr(vas, 'EXPLORE_END_TURN_RATE', 0.0)
        off = _play(POLICY, seed)
        monkeypatch.undo()
        assert off[2] == 0 and off[0] == p1[0] and off[3] == p1[3]


@needs_served
def test_p1_explore_is_deterministic_per_seed():
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    first = _play(POLICY, 4500001)
    assert first[2] > 0  # this seed explores, so the draw is part of what repeats
    assert _play(POLICY, 4500001) == first
    assert _play(POLICY, 4500002)[0] != first[0]


def test_t13_declaration():
    t10 = json.loads((ROOT / 'experiments' / 'value-data-t10.json').read_text())
    t13 = json.loads((ROOT / 'experiments' / 'value-data-t13.json').read_text())
    assert t13['policy'] == POLICY and t13['seeds'] == [4500000, 400000]
    assert t13['split'] == {'train': [4500000, 380000], 'test': [4880000, 20000]}
    assert (t13['point'], t13['stride'], t13['shard_games']) == ('end_turn', 3, 5000)
    assert t13['max_turns'] == t10['max_turns']
    assert {k: t13[k] for k in ('decision_rate', 'candidates', 'playouts', 'schema')} == \
        {k: t10[k] for k in ('decision_rate', 'candidates', 'playouts', 'schema')}
    cfg = direct_shards.build_effective_config(t13)
    assert sum(n for _, n in cfg['split'].values()) == t13['seeds'][1]
    from check_seed_blocks import overlaps
    first, count = t13['seeds']
    _, hits = overlaps(first, first + count - 1, tree=ROOT, own={'value-data-t13.json', 'value-data-v3-t13.json'})  # + its encoder-v3 re-encode (same games)
    assert hits == []


# ---- move records ----------------------------------------------------------------------------------------------

@pytest.fixture
def temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


class _InProcessPool:
    def __init__(self, n):
        self.n = n

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, fn, jobs, chunksize=1):
        return [fn(j) for j in jobs]


def _produce(tmp_path, cfg, name, module=direct_shards):
    path = tmp_path / f'{name}.json'
    path.write_text(json.dumps(cfg))
    out = tmp_path / name
    module.main(['--config', str(path), '--output', str(out), '--workers', '1'])
    return out


def _forbid_choose(monkeypatch):
    from catan_ai import bots

    real = bots.make_policy

    def no_choose(name, rng=None):
        bot = real(name, rng)

        def refuse(*_):
            raise AssertionError('rebuild called the policy')
        bot.choose = refuse
        return bot
    monkeypatch.setattr(bots, 'make_policy', no_choose)


def _assert_rebuilds(out, cfg, monkeypatch):
    done = json.loads((out / 'DONE.json').read_text())
    assert done['action_record']['schema'] == direct_shards.ACTION_RECORD_SCHEMA
    _forbid_choose(monkeypatch)
    rebuilt_games = 0
    for split in cfg['split']:
        for sidecar_path in sorted(out.glob(f'{split}-*.json')):
            sidecar = json.loads(sidecar_path.read_text())
            side = out / sidecar['actions_file']
            assert side.name == f'{sidecar_path.stem}.actions.jsonl.gz'
            assert sidecar['actions_sha256'] == train_value_v2.file_sha256(side)
            assert done['shard_actions_sha256'][sidecar_path.stem] == sidecar['actions_sha256']
            with np.load(sidecar_path.with_suffix('.npz')) as z:
                stored = {k: z[k] for k in train_value_v2.ARRAYS}
            records = direct_shards.read_action_records(side)
            assert [r['seed'] for r in records] == list(range(sidecar['seeds'][0], sidecar['seeds'][1] + 1))
            xs, ys, games, leaf, shared = [], [], [], [], []
            for record in records:
                gx, gy, gk, outcome = direct_shards.rebuild_rows(
                    record, cfg['policy'], cfg['point'], cfg['stride'], cfg['max_turns'], cfg.get('tiles_dtype'))
                assert outcome == sidecar['outcomes'][str(record['seed'])]
                assert record['winner'] == outcome['winner']
                xs += gx
                ys += gy
                games += [record['seed']] * len(gx)
                leaf += [k[2] for k in gk]
                shared += [k[3] for k in gk]
                rebuilt_games += 1
            rebuilt = {'x': np.asarray(xs, dtype=np.float16), 'y': np.asarray(ys, dtype=np.uint8),
                       'game': np.asarray(games, dtype=np.int32), 'leaf': np.asarray(leaf, dtype=np.float32),
                       'shared': np.asarray(shared, dtype=np.float32)}
            for key in train_value_v2.ARRAYS:
                assert rebuilt[key].tobytes() == stored[key].tobytes(), f'{sidecar_path.stem} {key}'
    return rebuilt_games


@pytest.mark.parametrize('point,stride', [('end_turn', 3), ('roll', 2), ('setup', 1)])
def test_move_record_rebuilds_rows_bit_exactly_without_the_policy(tmp_path, monkeypatch, temp_checkpoint,
                                                                  point, stride):
    cfg = {'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': point, 'stride': stride,
           'shard_games': 2, 'split': {'train': [130, 2], 'test': [132, 1]}}
    out = _produce(tmp_path, cfg, f'rec_{point}')
    assert _assert_rebuilds(out, cfg, monkeypatch) == 3
    assert len(train_value_v2.shards(out, 'train')['y']) > 0


def test_move_record_is_deterministic_and_covers_truncated_games(tmp_path, monkeypatch, temp_checkpoint):
    cfg = {'policy': 'planner_offer_accept', 'max_turns': 3, 'point': 'end_turn', 'stride': 1,
           'shard_games': 2, 'split': {'train': [150, 2]}}
    a, b = _produce(tmp_path, cfg, 'a'), _produce(tmp_path, cfg, 'b')
    assert (a / 'train-0000.actions.jsonl.gz').read_bytes() == (b / 'train-0000.actions.jsonl.gz').read_bytes()
    records = direct_shards.read_action_records(a / 'train-0000.actions.jsonl.gz')
    assert all(r['winner'] is None and r['turns'] == 3 and r['actions'] for r in records)
    assert _assert_rebuilds(a, cfg, monkeypatch) == 2
    with gzip.open(a / 'train-0000.actions.jsonl.gz', 'rt') as stream:
        assert len(stream.read().splitlines()) == 2


def test_tampered_move_record_fails_rebuild(tmp_path, temp_checkpoint):
    cfg = {'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': 'end_turn', 'stride': 3,
           'shard_games': 1, 'split': {'train': [160, 1]}}
    out = _produce(tmp_path, cfg, 'tamper')
    record = direct_shards.read_action_records(out / 'train-0000.actions.jsonl.gz')[0]
    record['actions'] = record['actions'][:-1]
    with pytest.raises(ValueError, match='does not end where the game did'):
        direct_shards.rebuild_rows(record, cfg['policy'], 'end_turn', 3, 1000)


@needs_served
def test_t13_policy_move_record_rebuilds_rows_bit_exactly(tmp_path, monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    t13 = json.loads((ROOT / 'experiments' / 'value-data-t13.json').read_text())
    cfg = {**t13, 'shard_games': 2, 'split': {'train': [4500001, 2]}}
    out = _produce(tmp_path, cfg, 't13')
    sidecar = json.loads((out / 'train-0000.json').read_text())
    assert sidecar['bot_identity']['setup_net_sha256'] == json.loads(
        (ROOT / 'checkpoints' / 'value_tiles_va_p1.meta.json').read_text())['npz_sha256']
    assert _assert_rebuilds(out, cfg, monkeypatch) == 2


def _pre_record_producer(tmp_path):
    try:
        source = subprocess.run(['git', 'show', f'{PRE_RECORD_PRODUCER}:scripts/direct_shards.py'], cwd=ROOT,
                                capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip(f'git object {PRE_RECORD_PRODUCER} unavailable (shallow checkout)')
    path = tmp_path / 'direct_shards_pre_record.py'
    path.write_text(source)
    spec = importlib.util.spec_from_file_location('direct_shards_pre_record', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('point,stride', [('end_turn', 3), ('roll', 4), ('setup', 1)])
def test_existing_outputs_are_unchanged_by_move_records(tmp_path, monkeypatch, temp_checkpoint, point, stride):
    old = _pre_record_producer(tmp_path)
    monkeypatch.setattr(_worker_env, 'Pool', _InProcessPool)
    cfg = {'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': point, 'stride': stride,
           'shard_games': 2, 'split': {'train': [170, 2], 'test': [172, 2]}}
    before, after = _produce(tmp_path, cfg, 'before', old), _produce(tmp_path, cfg, 'after')
    added = {'actions_file', 'actions_sha256', 'action_record_schema'}
    for stem in ('train-0000', 'test-0000'):
        with np.load(before / f'{stem}.npz') as a, np.load(after / f'{stem}.npz') as b:
            assert sorted(a.files) == sorted(b.files)
            for key in a.files:
                assert a[key].dtype == b[key].dtype and a[key].tobytes() == b[key].tobytes(), f'{stem} {key}'
        old_side = json.loads((before / f'{stem}.json').read_text())
        new_side = json.loads((after / f'{stem}.json').read_text())
        assert set(new_side) - set(old_side) == added
        old_side.pop('npz_sha256')  # zip member timestamps differ between any two writes
        assert old_side == {k: v for k, v in new_side.items() if k not in added | {'npz_sha256'}}
    old_done = json.loads((before / 'DONE.json').read_text())
    new_done = json.loads((after / 'DONE.json').read_text())
    assert set(new_done) - set(old_done) == {'shard_actions_sha256', 'action_record'}
    for key in ('config', 'config_sha256', 'bot_identity', 'shard_outcomes_sha256', 'truncated_games'):
        assert old_done[key] == new_done[key]
    for split in ('train', 'test'):
        a, b = train_value_v2.shards(before, split), train_value_v2.shards(after, split)
        for key in train_value_v2.ARRAYS:
            assert a[key].tobytes() == b[key].tobytes()


# ---- launch preflight (Codex HOLD @29321b5) ---------------------------------------------------------------------

def test_direct_shards_refuses_an_unasserted_economic_checkpoint(tmp_path, temp_checkpoint):
    import hashlib
    import os
    cfg = {'policy': 'planner_offer_accept', 'max_turns': 1000, 'point': 'end_turn', 'stride': 3,
           'shard_games': 1, 'split': {'train': [180, 1]}}
    path = tmp_path / 'expect.json'
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='is not the asserted'):
        direct_shards.main(['--config', str(path), '--output', str(tmp_path / 'bad'), '--workers', '1',
                            '--expect-checkpoint-sha256', '0' * 64])
    assert not (tmp_path / 'bad').exists()
    want = hashlib.sha256(Path(os.environ['CATAN_PARAMETER_MODEL']).read_bytes()).hexdigest()
    direct_shards.main(['--config', str(path), '--output', str(tmp_path / 'good'), '--workers', '1',
                        '--expect-checkpoint-sha256', want])
    done = json.loads((tmp_path / 'good' / 'DONE.json').read_text())
    assert done['provenance']['asserted_checkpoint_sha256'] == want == done['checkpoint_sha256']


@pytest.mark.parametrize('name', ['CATAN_PARAMETER_MODEL', 'CATAN_MODEL_PATH'])
def test_preflight_refuses_a_model_override(name):
    import t13_preflight
    with pytest.raises(SystemExit, match=f'refusing: {name}'):
        t13_preflight.check({'policy': POLICY}, environ={name: '/tmp/other.json'})


def test_preflight_refuses_uncompensated_float_sum(monkeypatch):
    import t13_preflight
    from catan_ai.numeric import csum
    assert csum([1e16, 1.0, -1e16]) == 1.0
    monkeypatch.setattr(t13_preflight, 'csum', lambda xs: 0.0)
    with pytest.raises(SystemExit, match='not compensated'):
        t13_preflight.check({'policy': POLICY}, environ={})


@needs_served
def test_preflight_asserts_the_bound_checkpoint(monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    import hashlib
    import t13_preflight
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    t13 = json.loads((ROOT / 'experiments' / 'value-data-t13.json').read_text())
    out = t13_preflight.check(t13, environ={})
    assert out['checkpoint_sha256'] == hashlib.sha256(
        (ROOT / 'checkpoints' / 'planner_parameter.json').read_bytes()).hexdigest()
    assert out['bot_identity']['checkpoint_sha256'] == out['checkpoint_sha256']


def test_launcher_clears_overrides_and_checks_the_frozen_trace():
    import t13_preflight
    import test_t9_trace_parity
    text = (ROOT / 'scripts' / 'launch_t13.sh').read_text()
    unset = text.index('unset CATAN_PARAMETER_MODEL CATAN_MODEL_PATH')
    assert unset < text.index('scripts/cython_run.py --')
    assert '--expect-checkpoint-sha256 "$CKPT"' in text and 'scripts/t13_preflight.py' in text
    assert f'ROW9_TRACE={t13_preflight.ROW9_TRACE}' in text
    assert t13_preflight.ROW9_TRACE == test_t9_trace_parity.ROW9_TRACE
    assert 'trace_hash.py --policy planner_pv2_tiles_va_t9' in text and '--seed 2690000 --games 16' in text
