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
    assert "'goodsettler': goodsettler_identity()" in src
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
