"""value-data-vpto-500k (scripts/onpolicy_rows.py) and its consumer value-t19: declaration, lineups, resume, gate."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
EXP = ROOT / 'experiments'
DECL = EXP / 'value-data-vpto-500k.json'


def _done(value):
    import concurrent.futures
    fut = concurrent.futures.Future()
    fut.set_result(value)
    return fut


def _ready(tmp_path, **changes):
    cfg = {**json.loads(DECL.read_text()), 'status': 'ready', **changes}
    path = tmp_path / 'decl.json'
    path.write_text(json.dumps(cfg))
    return path


def test_production_refuses_until_selected_and_ready(tmp_path):
    import onpolicy_rows as op
    with pytest.raises(op.Refused, match='selected_seat is null'):
        op.load_config(DECL)
    raw = json.loads(DECL.read_text())
    with pytest.raises(op.Refused, match='not ready'):
        op.load_config(_ready(tmp_path, status='predeclared', selected_seat=raw['seat_options']['vp']))
    with pytest.raises(op.Refused, match='not one of'):
        op.load_config(_ready(tmp_path, selected_seat='plugin:scripts.value_swap_seat:make_r15_seat:x'))
    for key in ('vpto', 'vp'):
        cfg = op.load_config(_ready(tmp_path, selected_seat=raw['seat_options'][key]))
        assert cfg['seats']['ours'] == raw['seat_options'][key]


def test_seat_options_are_the_two_r16_stack_factories_on_t15c():
    from value_swap_seat import FACTORY_BASES, PINS
    raw = json.loads(DECL.read_text())
    assert raw['seat_options'] == {
        'vpto': 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c',
        'vp': 'plugin:scripts.value_swap_seat:make_r16_vplace_seat:checkpoints/value-t15c'}
    assert {'make_r16_vp_to_seat', 'make_r16_vplace_seat'} <= set(FACTORY_BASES)
    assert 'checkpoints/value-t15c' in PINS
    assert raw['seats']['gs'] == 'plugin:tools.openhex.goodsettler:make:uniform'
    assert raw['seats']['catanrl'] == 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def test_lineups_hold_50_25_25_in_every_block_and_shard():
    import onpolicy_rows as op
    cfg = op.load_config(DECL, smoke_seat='vpto')
    names = [op.lineup(cfg, 21500000 + i, i)[0] for i in range(8)]
    assert names == ['self', 'self', 'gs3', 'crl3'] * 2
    full = json.loads(DECL.read_text())
    assert full['shard_games'] % full['lineup_cycle'] == 0
    for i in range(400):
        name, labels, rotation = op.lineup(cfg, 21000000 + i, i)
        assert labels == cfg['lineups'][name]['seats'] and labels[0] == 'ours' and 0 <= rotation < 4
        assert rotation == op.lineup(cfg, 21000000 + i, i)[2]   # a function of the seed only


def test_split_shards_and_seed_blocks():
    import onpolicy_rows as op
    from check_seed_blocks import declared, intervals
    raw = json.loads(DECL.read_text())
    assert raw['split'] == {'train': [21000000, 475000], 'test': [21475000, 25000]}
    cfg = {**raw, 'seats': {'ours': 'x', **raw['seats']}}
    plan = op.shards_of(cfg)
    assert len(plan) == 100 and plan[0] == ('train', 0, 21000000, 0) and plan[-1] == ('test', 4, 21495000, 20000)
    mine = declared(raw, [], 'mine')
    assert mine and all(lo >= 21000000 and hi <= 21500107 for lo, hi, _ in mine)
    others = [(lo, hi, src) for lo, hi, src in intervals(ROOT) if 'value-data-vpto-500k' not in str(src)]
    assert not [(lo, hi, s) for lo, hi, s in others for a, b, _ in mine if lo <= b and hi >= a]


def _fake_shard(out, stem_name, split='train', number=0):
    import onpolicy_rows as op
    stem = out / stem_name
    for kind, path in op.shard_paths(stem).items():
        path.write_bytes(kind.encode())
    op.publish_ok(stem, {'split': split, 'number': number,
                         'sha256': {k: hashlib.sha256(k.encode()).hexdigest() for k in op.SHARD_FILES}})
    return stem


def test_resume_counts_only_sealed_shards_and_clears_partials(tmp_path):
    import onpolicy_rows as op
    stem = _fake_shard(tmp_path, 'train-0000')
    assert op.complete(stem, 'train', 0) is not None
    assert not list((tmp_path / 'ok').glob('.*'))   # the temporary record is gone once linked
    partial = tmp_path / 'train-0001'
    op.shard_paths(partial)['npz'].write_bytes(b'half')
    assert op.complete(partial, 'train', 1) is None
    assert op.clear_partial(partial) == ['train-0001.npz'] and not list(tmp_path.glob('train-0001*'))
    with pytest.raises(op.Refused, match='never cleared'):
        op.clear_partial(stem)
    with pytest.raises(FileExistsError):   # an ok record is never replaced
        op.publish_ok(stem, {})
    # ok markers live outside the names the shard inventory globs (train_value_v2.iter_shards)
    assert {p.name for p in tmp_path.glob('train-*.json')} == {'train-0000.json'}   # the sidecar only


def test_malformed_conflicting_or_tampered_ok_records_fail_closed_without_deleting(tmp_path):
    import onpolicy_rows as op
    stem = _fake_shard(tmp_path, 'train-0000')
    with pytest.raises(op.Refused, match='another shard'):
        op.complete(stem, 'train', 3)
    op.shard_paths(stem)['replays.jsonl.gz'].write_bytes(b'tampered')
    with pytest.raises(op.Refused, match='differs'):
        op.complete(stem, 'train', 0)
    torn = tmp_path / 'train-0002'
    op.shard_paths(torn)['npz'].write_bytes(b'npz')
    op.ok_path(torn).write_text('{"split": "train", "sha2')   # a torn ok record
    with pytest.raises(op.Refused, match='malformed'):
        op.complete(torn, 'train', 2)
    assert op.shard_paths(torn)['npz'].exists() and op.ok_path(torn).exists()
    assert op.shard_paths(stem)['npz'].exists()


def _cyclic_rows(monkeypatch, seed, select, handoffs=64):
    """game_rows on a synthetic replay of ``handoffs`` cyclic end_turns (seat = turn-order position k % 4); only the
    native replay and the encoder are stubbed."""
    import catanrl_value_rows as crl
    from catan_ai import encoding, observation

    class Game:
        phase, winner, turn = 'actions', 0, 0

    class Seats:
        @staticmethod
        def color(seat):
            return f'c{seat}'

    def native_replay(replay, on_end_turn):
        game = Game()
        for k in range(handoffs):
            game.turn = k
            on_end_turn(game, k % 4)
        return game, Seats()

    monkeypatch.setattr(crl, 'native_replay', native_replay)
    monkeypatch.setattr(encoding, 'encode', lambda view, world: [0.0])
    monkeypatch.setattr(observation.Observation, 'for_policy', staticmethod(lambda game, seat, stub: None))
    replay = {'seed': seed, 'players': [{'color': f'c{s}', 'botId': f'b{s}'} for s in range(4)], 'winnerBotId': 'b0'}
    rows, _ = crl.game_rows(replay, 4, lambda view: None, None, select=select)
    return [seat for _, seat, *_ in rows]


def test_row_selector_covers_every_position_of_every_lineup(monkeypatch):
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    cfg = op.load_config(DECL, smoke_seat='vpto')
    for split, (lo, _) in raw['split'].items():
        new, old = {}, {}
        for i in range(400):
            seed = lo + i
            name = op.lineup(cfg, seed, i)[0]
            for seat in _cyclic_rows(monkeypatch, seed, op.row_selector(seed, 4)):
                new[(name, seat)] = new.get((name, seat), 0) + 1
            for seat in _cyclic_rows(monkeypatch, seed, None):   # the gs root's seed-offset selector
                old[(name, seat)] = old.get((name, seat), 0) + 1
        assert sum(new.values()) == sum(old.values()) == 400 * 16   # same budget: one row per 4 handoffs
        assert len(old) == 4, f'{split}: the seed-offset selector aliases the lineup cycle: {sorted(old)}'
        assert set(new) == {(n, p) for n in ('self', 'gs3', 'crl3') for p in range(4)}
        for n, share in (('self', 200), ('gs3', 100), ('crl3', 100)):
            for p in range(4):
                assert abs(new[(n, p)] - share * 4) <= share * 4 * 0.25, (split, n, p, new[(n, p)])


def _game(seed, seats, runtimes):
    return {'game': {'seed': seed, 'seats': seats, 'gs_runtimes': runtimes}}


def test_every_goodsettler_seat_must_report_the_session_probe():
    import onpolicy_rows as op
    probe = {'engine_sha256': 'e', 'torch': '2.5.1', 'numpy': '2.2.6', 'weights_sha256': 'w', 'threads': 1,
             'source': 's'}
    seats = ['gs', 'ours', 'gs', 'gs']
    good = _game(1, seats, {'0': dict(probe), '2': dict(probe), '3': dict(probe)})
    op.check_goodsettler([good, _game(2, ['ours'] * 4, {})], probe)
    with pytest.raises(op.Refused, match='another runtime'):
        op.check_goodsettler([_game(3, seats, {'0': probe, '2': {**probe, 'torch': '2.6.0'}, '3': probe})], probe)
    with pytest.raises(op.Refused, match='seated at'):   # a missing identity refuses
        op.check_goodsettler([_game(4, seats, {'0': probe, '2': probe})], probe)
    with pytest.raises(op.Refused, match='seated at'):
        op.check_goodsettler([_game(5, ['ours'] * 4, {'1': probe})], probe)


def test_session_identity_pins_the_goodsettler_probe():
    import inspect
    import onpolicy_rows as op
    src = inspect.getsource(op.session_identity) + inspect.getsource(op.run)
    assert "'goodsettler': goodsettler_identity(cfg)" in src
    assert "check_goodsettler(results, ident['goodsettler'])" in src


def test_t19_is_t17w_plus_the_vpto_root_warm_from_t15c():
    import value_arms as va
    t17w, t19 = (json.loads((EXP / n).read_text()) for n in ('value-t17w.json', 'value-t19.json'))
    common, spec = va.arm_spec(t19, 't19')
    _, sw = va.arm_spec(t17w, 't17w')
    assert spec['data'] == sw['data'] + ['vpto'] and spec['sample'] == {'vpto': 9000000}
    assert {k: v for k, v in t19['roots'].items() if k != 'vpto'} == t17w['roots']
    assert t19['roots']['vpto']['declaration'] == 'value-data-vpto-500k.json'
    for key in ('init', 'reference', 'selection', 'common', 'storage'):
        assert t19[key] == t17w[key]
    assert spec['init_from'] == 'init' and va.init_sha256(t19, spec) == t17w['init']['pt_sha256']
    assert common == {**t17w['common'], 'learning_rate': 0.0003, 'epochs': 1}
    gate = t19['gate']
    for key in ('tests', 'all_arms', 'control'):
        assert gate[key] == t17w['gate'][key]
    assert gate['capacity_arms']['arms'] == ['t19'] and gate['forgetting']['arm'] == 't15c'
    assert gate['forgetting']['pt_sha256'] == t17w['init']['pt_sha256']
    assert set(gate['forgetting']['tests']) == set(gate['control']['tests'])
    decl = json.loads(DECL.read_text())
    from train_value_v2 import DATA_KEYS
    assert all(k in decl or k == 'roots' for k in DATA_KEYS)


def test_replays_are_written_at_level_6_with_arena_value_rows_content(tmp_path):
    import gzip
    import arena_value_rows as avr
    import onpolicy_rows as op
    results = [{'game': {'seed': s}, 'sha256': f'h{s}', 'skip': None, 'replay': json.dumps({'s': s} | {
        'pad': list(range(300))}).encode()} for s in range(5)] + [{'game': {'seed': 9}, 'sha256': None,
                                                                     'skip': 'unhealthy', 'replay': None}]
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    op.write_games(tmp_path / 'a', 'train', 0, results)
    avr.write_games(tmp_path / 'b', 'train', 0, results)
    for name in ('train-0000.games.jsonl.gz', 'train-0000.replays.jsonl.gz'):
        a, b = (gzip.decompress((tmp_path / d / name).read_bytes()) for d in 'ab')
        assert a == b
    raw = (tmp_path / 'a' / 'train-0000.replays.jsonl.gz').read_bytes()
    assert raw[8] == 0 and op.REPLAY_GZIP_LEVEL == 6   # XFL 0: neither the level-9 (2) nor level-1 (4) flag
    assert raw != (tmp_path / 'b' / 'train-0000.replays.jsonl.gz').read_bytes() or len(raw) < 64


def test_identity_drift_refuses_and_a_restored_identity_does_not_auto_seal(tmp_path, monkeypatch):
    """Codex finding on 590b8df: ok records published before a failing end-of-session drift check were counted by
    the next session, which sealed with zero games played. Drift -> refusal -> restored identity must replay."""
    import concurrent.futures
    import onpolicy_rows as op
    cfg = op.load_config(DECL, smoke_seat='vpto')
    A = {'source': {'head': 'a' * 40, 'dirty': False}, 'catanrl': {'v': 'A'}, 'goodsettler': {'engine_sha256': 'g'}}
    now = {'identity': dict(A)}
    played = []

    class Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, tasks, chunksize=1):
            return [fn(t) for t in tasks]

        def submit(self, fn, task):
            return _done(fn(task))

    def play(task):
        seed = task[0]
        played.append(seed)
        return {'index': seed, 'skip': None, 'game': {'seed': seed, 'seats': ['ours'] * 4, 'gs_runtimes': {},
                                                       'lineup': 'self', 'play_s': 1.0}}

    def write(out, split, number, seeds, results, session, cfg=None):
        stem = op.stem_of(out, split, number)
        for kind, path in op.shard_paths(stem).items():
            path.write_bytes(f'{kind}{seeds[0]}'.encode())
        rec = {'split': split, 'number': number, 'session': session, 'rows': 4, 'seeds': [seeds[0], seeds[-1]],
               'counts': {'games': len(results), 'unhealthy': 0, 'truncated': 0}, 'lineups': {'self': len(results)},
               'sha256': {k: op.file_sha(p) for k, p in op.shard_paths(stem).items()}}
        op.publish_ok(stem, rec)
        return rec

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(op, 'play', play)
    monkeypatch.setattr(op, 'write_complete_shard', write)
    monkeypatch.setattr(op, 'session_identity', lambda cfg, path, smoke: {**A, 'config_sha256': op.file_sha(path)})
    monkeypatch.setattr(op, 'current_identity', lambda cfg: now['identity'])
    monkeypatch.setattr(op, 'seal', lambda cfg, out, plan, recs, ident, prov: {
        'status': 'sealed', 'sessions': [r['session'] for r in recs.values()]})
    out = tmp_path / 'gen'
    quiet = lambda *a, **k: None   # noqa: E731

    # session 1 writes both shards, then the catanrl identity drifts before its end-of-session check
    orig_verify = op.verify_session
    calls = {'n': 0}

    def verify_then_drift(cfg_, ident, out_, sid):
        calls['n'] += 1
        if calls['n'] == 3:   # after the two per-shard checks passed: the end-of-session check sees drift
            now['identity'] = {**A, 'catanrl': {'v': 'B'}}
        return orig_verify(cfg_, ident, out_, sid)

    monkeypatch.setattr(op, 'verify_session', verify_then_drift)
    with pytest.raises(op.Refused, match='catanrl'):
        op.run(cfg, DECL, out, 2, smoke=True, log=quiet)
    assert len(played) == 8 and len(list((out / 'invalid').glob('*.json'))) == 1
    assert not list((out / 'ok').glob('*.json')) and len(list((out / 'quarantine').rglob('*.npz'))) == 2

    # identity restored: the quarantined shards are played again, never counted, and the run seals on new ones
    now['identity'] = dict(A)
    monkeypatch.setattr(op, 'verify_session', orig_verify)
    result = op.run(cfg, DECL, out, 2, smoke=True, log=quiet)
    assert len(played) == 16 and result['status'] == 'sealed'
    bad = next((out / 'invalid').glob('*.json')).stem
    assert bad not in result['sessions'] and len(set(result['sessions'])) == 1

    # drift at a shard boundary publishes nothing for that shard
    out2 = tmp_path / 'gen2'
    now['identity'] = {**A, 'source': {'head': 'b' * 40, 'dirty': False}}
    with pytest.raises(op.Refused, match='source'):
        op.run(cfg, DECL, out2, 2, smoke=True, log=quiet)
    assert not list((out2 / 'ok').glob('*.json')) and not list(out2.glob('*.npz'))


def test_interrupted_seal_is_never_final_and_a_resume_seals_without_replay(tmp_path, monkeypatch):
    """Codex HOLD on #486 @04e72c3: seal() wrote DONE.json in place; an interruption after its first byte left a
    torn '{' that run() and the launcher treated as sealed. The seal must publish atomically, a resume must
    finalize the intact shards without replaying any, and a malformed DONE.json must refuse."""
    import concurrent.futures
    import onpolicy_rows as op
    pytest.importorskip('numpy')   # seal reads train_value_v2.DATA_KEYS
    cfg = op.load_config(DECL, smoke_seat='vpto')
    A = {'source': {'head': 'a' * 40, 'dirty': False}, 'catanrl': {'v': 'A'}, 'goodsettler': {'engine_sha256': 'g'}}
    played = []

    class Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, tasks, chunksize=1):
            return [fn(t) for t in tasks]

        def submit(self, fn, task):
            return _done(fn(task))

    def play(task):
        played.append(task[0])
        return {'index': task[0], 'skip': None, 'game': {'seed': task[0], 'seats': ['ours'] * 4, 'gs_runtimes': {},
                                                          'lineup': 'self', 'play_s': 1.0}}

    def write(out, split, number, seeds, results, session, cfg=None):
        stem = op.stem_of(out, split, number)
        for kind, path in op.shard_paths(stem).items():
            path.write_bytes(f'{kind}{seeds[0]}'.encode())
        rec = {'split': split, 'number': number, 'session': session, 'rows': 4, 'seeds': [seeds[0], seeds[-1]],
               'counts': {'games': len(results), 'unhealthy': 0, 'truncated': 0}, 'lineups': {'self': len(results)},
               'sha256': {k: op.file_sha(p) for k, p in op.shard_paths(stem).items()}}
        op.publish_ok(stem, rec)
        return rec

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(op, 'play', play)
    monkeypatch.setattr(op, 'write_complete_shard', write)
    monkeypatch.setattr(op, 'session_identity', lambda cfg, path, smoke: {**A, 'config_sha256': op.file_sha(path)})
    monkeypatch.setattr(op, 'current_identity', lambda cfg: dict(A))
    real_dump = json.dump

    def torn_dump(obj, stream, *a, **k):   # the seal's write dies after its first byte
        if isinstance(obj, dict) and obj.get('kind') == op.DONE_KIND and 'shards' in obj:
            stream.write('{')
            raise OSError('injected: interrupted while writing the seal')
        return real_dump(obj, stream, *a, **k)

    out = tmp_path / 'gen'
    quiet = lambda *a, **k: None   # noqa: E731
    monkeypatch.setattr(json, 'dump', torn_dump)
    with pytest.raises(OSError, match='injected'):
        op.run(cfg, DECL, out, 2, smoke=True, log=quiet)
    monkeypatch.setattr(json, 'dump', real_dump)
    assert len(played) == 8 and not (out / 'DONE.json').exists()   # an interrupted seal is no seal
    assert op.main(['--check-seal', '--out', str(out)]) == 2

    result = op.run(cfg, DECL, out, 2, smoke=True, log=quiet)       # resume: finalize, replay nothing
    assert result['status'] == 'sealed' and len(played) == 8
    assert not list(out.glob('.*.tmp')) and op.check_seal(out)['arrays_sha256'] == result['arrays_sha256']
    assert op.main(['--check-seal', '--out', str(out)]) == 0
    assert op.run(cfg, DECL, out, 2, smoke=True, log=quiet)['already'] and len(played) == 8

    for broken in ('{', '{"kind": "x"}'):   # a malformed or unbinding seal refuses everywhere, nothing deleted
        bad = tmp_path / f'bad{len(broken)}'
        bad.mkdir()
        (bad / 'DONE.json').write_text(broken)
        with pytest.raises(op.Refused):
            op.run(cfg, DECL, bad, 2, smoke=True, log=quiet)
        assert op.main(['--check-seal', '--out', str(bad)]) == 2 and (bad / 'DONE.json').read_text() == broken
    run_rec = tmp_path / 'badrun'
    run_rec.mkdir()
    (run_rec / 'RUN.json').write_text('{"kind"')
    with pytest.raises(op.Refused, match='malformed run record'):
        op.run(cfg, DECL, run_rec, 2, smoke=True, log=quiet)


def _mock_producer(monkeypatch, refuse_identity=False):
    """run() with in-process fake games and shard files (as the drift and seal tests); returns the played seeds."""
    import concurrent.futures
    import onpolicy_rows as op
    A = {'source': {'head': 'a' * 40, 'dirty': False}, 'catanrl': {'v': 'A'}, 'goodsettler': {'engine_sha256': 'g'}}
    played = []

    class Pool:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, fn, tasks, chunksize=1):
            return [fn(t) for t in tasks]

        def submit(self, fn, task):
            return _done(fn(task))

    def play(task):
        played.append(task[0])
        return {'index': task[0], 'skip': None, 'game': {'seed': task[0], 'seats': ['ours'] * 4, 'gs_runtimes': {},
                                                          'lineup': 'self', 'play_s': 1.0}}

    def write(out, split, number, seeds, results, session, cfg=None):
        stem = op.stem_of(out, split, number)
        for kind, path in op.shard_paths(stem).items():
            path.write_bytes(f'{kind}{seeds[0]}'.encode())
        rec = {'split': split, 'number': number, 'session': session, 'rows': 4, 'seeds': [seeds[0], seeds[-1]],
               'counts': {'games': len(results), 'unhealthy': 0, 'truncated': 0}, 'lineups': {'self': len(results)},
               'sha256': {k: op.file_sha(p) for k, p in op.shard_paths(stem).items()}}
        op.publish_ok(stem, rec)
        return rec

    def identity(cfg, path, smoke):
        if refuse_identity:
            raise op.Refused('injected: identity refused')
        return {**A, 'config_sha256': op.file_sha(path)}

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', Pool)
    monkeypatch.setattr(op, 'play', play)
    monkeypatch.setattr(op, 'write_complete_shard', write)
    monkeypatch.setattr(op, 'session_identity', identity)
    monkeypatch.setattr(op, 'current_identity', lambda cfg: dict(A))
    return played


def test_a_smoke_seal_never_satisfies_the_500k_workload(tmp_path, monkeypatch):
    """Codex HOLD on #486 @9b583b9: run() and the launcher's --check-seal accepted a sealed 8-game smoke directory
    as the ready 475k + 25k VP+TO run. A seal is final only for its own workload; standalone checks still work."""
    import onpolicy_rows as op
    pytest.importorskip('numpy')   # seal reads train_value_v2.DATA_KEYS
    played = _mock_producer(monkeypatch)
    quiet = lambda *a, **k: None   # noqa: E731
    out = tmp_path / 'gen'
    assert op.run(op.load_config(DECL, smoke_seat='vpto'), DECL, out, 2, smoke=True, log=quiet)['status'] == 'sealed'
    assert len(played) == 8
    raw = json.loads(DECL.read_text())
    for seat in ('vpto', 'vp'):
        ready = _ready(tmp_path, selected_seat=raw['seat_options'][seat])
        with pytest.raises(op.Refused, match='not this workload|another'):
            op.run(op.load_config(ready), ready, out, 2, log=quiet)
        assert op.main(['--check-seal', '--config', str(ready), '--out', str(out)]) == 2
    with pytest.raises(op.Refused, match='another'):   # the other smoke seat is another workload too
        op.check_seal(out, op.load_config(DECL, smoke_seat='vp'), DECL)
    assert op.main(['--check-seal', '--out', str(out)]) == 0                                     # standalone
    assert op.main(['--check-seal', '--config', str(DECL), '--smoke-seat', 'vpto', '--out', str(out)]) == 0
    assert op.run(op.load_config(DECL, smoke_seat='vpto'), DECL, out, 2, smoke=True, log=quiet)['already']
    assert len(played) == 8
    launcher = (ROOT / 'scripts' / 'launch_gen500k.sh').read_text()
    assert 'onpolicy_rows.py --check-seal --config "$CONFIG" ${HOSTARG[@]+"${HOSTARG[@]}"} --out "$OUT"' in launcher


def test_unrelated_temporaries_survive_and_only_own_publications_are_cleared(tmp_path, monkeypatch):
    """Codex HOLD on #486 @9b583b9: run() deleted every hidden *.tmp in the output root, before session_identity,
    even when it refused. Only this producer's interrupted RUN/DONE/ok publications go, after the identity check."""
    import onpolicy_rows as op
    cfg = op.load_config(DECL, smoke_seat='vpto')
    quiet = lambda *a, **k: None   # noqa: E731
    out = tmp_path / 'gen'
    (out / 'ok').mkdir(parents=True)
    keep = [out / '.unrelated.tmp', out / '.RUN.json.tmp', out / '.DONE.json.x1.tmp', out / 'ok' / '.notes.tmp',
            out / 'ok' / '.train-0000.json.7.tmp']
    own = [out / '.RUN.json.4242.tmp', out / '.DONE.json.17.tmp', out / 'ok' / '.smoke-0001.json.99.tmp']
    for p in keep + own:
        p.write_text('x')
    _mock_producer(monkeypatch, refuse_identity=True)
    with pytest.raises(op.Refused, match='injected'):
        op.run(cfg, DECL, out, 2, smoke=True, log=quiet, max_shards=0)
    assert all(p.exists() for p in keep + own)   # a refused session touches nothing
    _mock_producer(monkeypatch)
    assert op.run(cfg, DECL, out, 2, smoke=True, log=quiet, max_shards=0)['status'] == 'partial'
    assert all(p.exists() for p in keep) and not any(p.exists() for p in own)
