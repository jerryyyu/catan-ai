"""S0 round 2 producer (scripts/s0_recorder_r15.py): Release 15 through the unchanged reviewed recorder.

* the reviewed Release 13 recorder is byte-identical to its Codex PASS and its globals are untouched outside
  ``release15()`` (also after an exception);
* the round 2 config pins Release 15's value swap and is refused by the Release 13 path (and vice versa);
* recorded Release 15 games equal unrecorded ones action for action, and the afterstates tile every contested plan,
  D2 steal plans included (skips without torch or the local exports)."""
import functools
import hashlib
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import s0_recorder as s0  # noqa: E402
from scripts import s0_recorder_r15 as r15  # noqa: E402

RECORDER_PASS_SHA256 = '313da4339aad22f3cf8d82a385267369a1c2d7e6904f6c514cfde0c4b477fd66'  # 15967f44, Codex PASS
CONFIG = json.loads((ROOT / 'experiments' / 's0-r15.json').read_text())
BULK = json.loads((ROOT / 'experiments' / 's0-bulk.json').read_text())
SEED = 31200101   # inside no declared block; tests only (contested decisions with D2 steal plans)


def test_reviewed_recorder_is_byte_identical_and_unbound():
    assert hashlib.sha256((ROOT / 'scripts' / 's0_recorder.py').read_bytes()).hexdigest() == RECORDER_PASS_SHA256
    assert s0.POLICY == 'planner_hybrid_158k' and s0.make_bots.__module__ == 'scripts.s0_recorder'
    original = s0.make_bots
    with r15.release15() as rec:
        assert rec is s0 and s0.POLICY == r15.POLICY and s0.make_bots is r15.make_bots
    assert s0.POLICY == 'planner_hybrid_158k' and s0.make_bots is original
    with pytest.raises(RuntimeError):
        with r15.release15():
            raise RuntimeError('boom')
    assert s0.POLICY == 'planner_hybrid_158k' and s0.make_bots is original


def test_round2_config_pins_release15_and_fresh_blocks():
    r15.check_config(CONFIG)
    env = {'CATAN_TILES_ACCEL': '1'}
    with pytest.raises(ValueError):
        s0.check_pins(CONFIG, 'float32', env, afterstates=True)   # the Release 13 path refuses Release 15
    with r15.release15():
        s0.check_pins(CONFIG, 'float32', env, afterstates=True)
        with pytest.raises(ValueError):
            s0.check_pins(BULK, 'float32', env, afterstates=True)  # and the Release 15 path refuses round 1
    for key, bad in (('stem', 'checkpoints/value_tiles_va_t12s'), ('base', 'planner_hybrid_158k'), ('npz_sha256', '0' * 64)):
        with pytest.raises(ValueError):
            r15.check_config(dict(CONFIG, value_swap=dict(CONFIG['value_swap'], **{key: bad})))
    assert CONFIG['status'] == 'predeclared' and CONFIG['afterstates'] is True and CONFIG['tiles_dtypes'] == ['float32']
    assert CONFIG['policy'] == r15.POLICY and '--afterstates' in CONFIG['launch']['command']
    assert 's0_recorder_r15.py' in CONFIG['launch']['command'] and CONFIG['gate']['receipts'].keys() == {'t12s', 't15c'}
    blocks = [range(s, s + n) for s, n in CONFIG['split'].values()]
    old = [range(s, s + n) for s, n in BULK['split'].values()]
    for b in blocks:
        assert not any(set(b) & set(o) for o in old) and SEED not in b
    for role in CONFIG['shard_roles']:
        start, count = CONFIG['split'][role]
        shards = [s0.shard_range(CONFIG, (role, k)) for k in range(CONFIG['shards'][role])]
        assert [s for _, s, _ in shards] == list(range(start, start + count, CONFIG['shard_games']))
        assert sum(n for *_, n in shards) == count


def _release15():
    pytest.importorskip('torch')
    from scripts import value_swap_seat as vs
    try:
        vs.verify(r15.STEM)
        from catan_ai import hybrid_serving as hs
        hs.resolve(hs.PRIMARY)
    except (ValueError, OSError):
        pytest.skip('Release 15 exports not installed')


@functools.lru_cache(maxsize=1)
def _recorded(seed):
    kept = []
    with r15.release15():
        moves, trace, rows, game, bots = s0.play(seed, record=True, tiles_dtype='float32', afterstates=kept)
        plain = s0.trace_sha(seed, tiles_dtype='float32')
    return moves, trace, rows, game, bots, kept, plain


def test_recorded_release15_equals_unrecorded_and_tiles_steal_plans(tmp_path):
    _release15()
    import numpy as np
    from scripts.direct_shards import _verified_record
    moves, trace, rows, game, bots, kept, plain = _recorded(SEED)
    assert trace == plain and game.winner is not None
    assert type(bots[0]).__name__.startswith('RecordingR15_') and bots[0].net.meta['npz_sha256'] == CONFIG['value_swap']['npz_sha256']
    contested = [r for r in rows if r['kind'] == 'searched' and len(set(r['first_moves'])) > 1]
    assert contested and {d for _, d, *_ in kept} == {r['decision_index'] for r in contested}
    by = {}
    for g, d, plan, w, x in kept:
        assert g == SEED and len(x) == 1324
        by.setdefault((d, plan), []).append((w, x))
    steals = 0
    for r in contested:
        for i, p in enumerate(r['plans']):
            got = by.get((r['decision_index'], i), [])
            assert (not got) == (p['raw'] == 'inf') and (not got or 0 < sum(w for w, _ in got) <= 1 + 1e-9)
            steals += bool(p['plan'] and p['plan'][-1]['type'] == 'steal')
            if [w for w, _ in got] == [1.0]:   # a plain plan's row reproduces the recorded t15c logit
                assert bots[0]._logits([np.asarray(got[0][1])])[0] == pytest.approx(p['raw'], abs=1e-4)
    assert steals, 'seed no longer reaches a D2 steal plan; pick another test seed'
    record = _verified_record(SEED, [f'{r15.POLICY}-{i}' for i in range(4)], game, moves, r15.POLICY, {})
    replay, sidecar = tmp_path / 'replay.actions.jsonl.gz', tmp_path / 'sidecar.jsonl'
    import gzip
    with gzip.open(replay, 'wt') as stream:
        stream.write(record + '\n')
    sidecar.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in rows))
    assert s0.verify_join(replay, sidecar) == len(rows)


# ------------------------------------------------------------------------------------------------ dispatch guard
def _receipt(arm, mode, **over):
    report = {'mode': mode, 'arm': arm, 'model_sha256': hashlib.sha256(arm.encode()).hexdigest(),
              'declaration_sha256': r15.ROUND1_DECLARATION_SHA256, 'pass': True, 'smoke': False,
              'checkpoint_smoke': False}
    report.update(over)
    return {k: v for k, v in report.items() if v is not _DROP}


_DROP = object()


def _ready(tmp_path, arms=('t15c',), passed=True, smoke=False, reports=None, paths=None):
    """A ready copy of the round 2 config whose gate names ``arms``, with tiles_policy_eval-shaped receipts written
    under ``tmp_path`` (``reports`` maps a declared path to a replacement report; ``paths`` replaces an arm's
    declared receipt list)."""
    cfg = json.loads(json.dumps(CONFIG))
    for arm, listed in (paths or {}).items():
        cfg['gate']['receipts'][arm] = listed
    pins = {}
    for arm in arms:
        for path in cfg['gate']['receipts'][arm]:
            mode = 's0dev' if 's0dev' in path else 'value'
            report = (reports or {}).get(path) or _receipt(arm, mode, **{'pass': passed, 'smoke': smoke})
            raw = json.dumps(report).encode()
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_bytes(raw)
            pins[path] = hashlib.sha256(raw).hexdigest()
    cfg['status'] = 'ready'
    cfg['gate']['round1_pass'] = {'arms': list(arms), 'receipts': pins}
    path = tmp_path / 's0-r15-ready.json'
    path.write_text(json.dumps(cfg))
    return path, cfg


@pytest.fixture
def dispatched(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(s0, 'run', lambda *a: calls.append(a) or {
        'config_sha256': hashlib.sha256(Path(a[0]).read_bytes()).hexdigest(),
        'replay': {}, 'sidecar': {}, 'truncated': 0, 'elapsed_s': 0})
    monkeypatch.setattr(r15, 'ROOT', tmp_path)
    monkeypatch.setattr(r15.check_round1, '__defaults__', (tmp_path,))
    return calls


def _argv(config, out, *extra):
    return [*extra, '--config', str(config), '--tiles-dtype', 'float32', '--afterstates', '--shard', 'train', '0',
            '--out', str(out)]


def test_ready_config_with_a_met_gate_dispatches(dispatched, tmp_path):
    path, _ = _ready(tmp_path)
    r15.main(_argv(path, tmp_path / 'out'))
    assert len(dispatched) == 1 and dispatched[0][0] == path and dispatched[0][3] == ('train', 0)
    assert s0.POLICY == 'planner_hybrid_158k'


def test_codex_repros_are_refused_before_run(dispatched, tmp_path):
    path, cfg = _ready(tmp_path)
    bad = tmp_path / 'bad.json'
    bad.write_text(json.dumps(dict(cfg, value_swap=dict(cfg['value_swap'], stem='checkpoints/value_tiles_va_t12s'))))
    out = str(tmp_path / 'out')
    refused = [
        ['--config=' + str(bad), '--out', out, '--shard', 'train', '0', '--afterstates'],
        ['--conf', str(bad), '--out', out, '--shard', 'train', '0', '--afterstates'],
        ['--config', str(path), '--config', str(bad), '--out', out, '--shard', 'train', '0', '--afterstates'],
        ['--config', str(path), '--out', out, '--out', out + '2', '--shard', 'train', '0'],
        _argv(ROOT / 'experiments' / 's0-r15.json', out),   # the predeclared file: round 1 gate not met
        _argv(bad, out),
    ]
    for argv in refused:
        with pytest.raises((ValueError, SystemExit)):
            r15.main(argv)
    for kwargs in ({'passed': False}, {'smoke': True}, {'arms': ()}):
        p, _ = _ready(tmp_path, **kwargs)
        with pytest.raises(ValueError):
            r15.main(_argv(p, out))
    p, c = _ready(tmp_path)
    (tmp_path / c['gate']['receipts']['t15c'][0]).write_text('{"pass": true}')   # receipt bytes moved off the pin
    with pytest.raises(ValueError):
        r15.main(_argv(p, out))
    p, c = _ready(tmp_path, arms=('t15c',))
    c['gate']['round1_pass']['arms'] = ['t12s']   # names an arm whose receipts are not pinned
    p.write_text(json.dumps(c))
    with pytest.raises(ValueError):
        r15.main(_argv(p, out))
    assert dispatched == []


def test_verify_and_compare_stay_read_only(dispatched, monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(s0, 'verify_join', lambda *a: seen.append(a) or 0)
    r15.main(['--verify', str(tmp_path)])
    assert len(seen) == 1
    for argv in (['--verify', str(tmp_path), '--config', str(ROOT / 'experiments' / 's0-r15.json')],
                 ['--verify', str(tmp_path), '--out', str(tmp_path / 'o')],
                 ['--verify=' + str(tmp_path)]):
        with pytest.raises((ValueError, SystemExit)):
            r15.main(argv)
    assert dispatched == [] and len(seen) == 1


def test_round1_receipts_must_be_one_full_pass_per_mode_on_one_checkpoint(dispatched, tmp_path):
    """Codex HOLD 2 on #459: unrelated, partial or smoke receipts never meet the gate."""
    s0dev, value = CONFIG['gate']['receipts']['t12s']
    t15c_model = hashlib.sha256(b'other checkpoint').hexdigest()
    out = tmp_path / 'out'
    refused = {
        'mixed arm (Codex repro)': dict(arms=('t12s',), reports={value: _receipt('t15c', 'value', model_sha256=t15c_model)}),
        'missing mode': dict(arms=('t12s',), paths={'t12s': [s0dev]}),
        'single path': dict(arms=('t12s',), paths={'t12s': [s0dev, s0dev]}),
        'duplicate mode': dict(arms=('t12s',), reports={value: _receipt('t12s', 's0dev')}),
        'model digest mismatch': dict(arms=('t12s',), reports={value: _receipt('t12s', 'value', model_sha256=t15c_model)}),
        'wrong declaration': dict(arms=('t12s',), reports={value: _receipt('t12s', 'value', declaration_sha256='0' * 64)}),
        'smoke missing': dict(arms=('t12s',), reports={value: _receipt('t12s', 'value', smoke=_DROP)}),
        'smoke true': dict(arms=('t12s',), reports={s0dev: _receipt('t12s', 's0dev', smoke=True)}),
        'checkpoint_smoke missing': dict(arms=('t12s',), reports={s0dev: _receipt('t12s', 's0dev', checkpoint_smoke=_DROP)}),
        'checkpoint_smoke true': dict(arms=('t12s',), reports={value: _receipt('t12s', 'value', checkpoint_smoke=True)}),
        'mode missing': dict(arms=('t12s',), reports={value: {k: v for k, v in _receipt('t12s', 'value').items() if k != 'mode'}}),
        'pass null': dict(arms=('t12s',), reports={value: _receipt('t12s', 'value', **{'pass': None})}),
    }
    for name, kwargs in refused.items():
        path, _ = _ready(tmp_path, **kwargs)
        with pytest.raises(ValueError):
            r15.main(_argv(path, out))
        assert dispatched == [], name
    path, _ = _ready(tmp_path, arms=('t12s', 't15c'))
    r15.main(_argv(path, out))
    assert len(dispatched) == 1


def test_round1_declaration_pin_is_the_reviewed_file():
    assert hashlib.sha256((ROOT / 'experiments' / 'tiles-policy-head.json').read_bytes()).hexdigest() \
        == r15.ROUND1_DECLARATION_SHA256
