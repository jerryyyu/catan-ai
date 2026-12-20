"""Cycle-2 500k declaration (experiments/value-data-r20-500k.json) and the producer's opt-in ``perf`` block
(scripts/onpolicy_rows.py PERF_KEYS): Release 20's record seat, the 40/40/20 lineup with the 2v2 mixed table, fresh
seeds, and the #588 segment writer giving the stock writer's decoded search bytes."""
import gzip
import json
from pathlib import Path
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT))
DECL = ROOT / 'experiments' / 'value-data-r20-500k.json'
C1 = ROOT / 'experiments' / 'value-data-r19-500k.json'
RECORD = 'plugin:scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat:'


def test_r20_declaration_selects_the_r20_record_seat_with_cycle_1_recording():
    import onpolicy_rows as op
    from value_swap_seat import PINS_V3
    raw, c1 = json.loads(DECL.read_text()), json.loads(C1.read_text())
    assert raw['status'] == 'ready' and raw['selected_seat'] == raw['seat_options']['r20_record'] == \
        RECORD + 'checkpoints/value-c01vm'
    assert PINS_V3['checkpoints/value-c01vm'][1].startswith('4d53cac2')
    for key in ('stride', 'search_record', 'point', 'world_policy', 'max_actions', 'shard_games', 'seats',
                'goodsettler_accel_runtime', 'tiles_dtype', 'tiles_accel', 'openhex_commit', 'max_unhealthy_fraction'):
        assert raw[key] == c1[key], key   # recording, rows and opponents exactly as cycle 1
    assert raw['search_record']['teacher']['fraction'] == 0.05 and raw['stride'] == 1
    for host in ('ultra', 'mini'):
        assert op.load_config(DECL, host=host)['seats']['ours'] == raw['selected_seat']


def test_r20_lineups_are_40_40_20_with_a_2v2_mixed_table():
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    assert raw['lineup_cycle'] == 10
    assert {k: (v['share'], v['seats']) for k, v in raw['lineups'].items()} == {
        'self': (4, ['ours'] * 4), 'gs3': (4, ['ours', 'gs', 'gs', 'gs']), 'mix_2v2': (2, ['ours', 'gs', 'ours', 'gs'])}
    cfg = op.load_config(DECL, host='mini')
    assert [op.lineup(cfg, 23440000 + i, i)[0] for i in range(10)] == ['self'] * 4 + ['gs3'] * 4 + ['mix_2v2'] * 2
    _, labels, rot = op.lineup(cfg, 23440008, 8)
    seats = [labels[(p - rot) % 4] for p in range(4)]
    assert seats[rot] == seats[(rot + 2) % 4] == 'ours'   # the two R20 seats sit opposite


def test_r20_seeds_are_the_reserved_cycle_2_block():
    raw = json.loads(DECL.read_text())
    blocks = sorted((lo, n) for h in raw['hosts'].values() for lo, n in h['split'].values())
    assert blocks[0][0] == 23_000_000 and sum(n for _, n in blocks) == 500_000
    assert all(a[0] + a[1] == b[0] for a, b in zip(blocks, blocks[1:]))   # contiguous, disjoint
    assert raw['hosts']['ultra']['workers'] == 28 and raw['hosts']['mini']['workers'] == 4
    assert sum(raw['hosts']['ultra']['split'][s][1] for s in ('train', 'test')) == 440_000
    assert raw['smoke']['seed'] == 23_500_000 and raw['tiles_qualification']['seed'] == 23_500_100


def test_perf_block_is_declared_booleans_only(tmp_path):
    import onpolicy_rows as op
    raw = json.loads(DECL.read_text())
    assert raw['perf'] == {'view_context': True, 'local_record': True, 'reuse_deflate': True}   # the qualified set
    assert set(raw['perf']) == op.PERF_KEYS
    for host in ('ultra', 'mini'):
        assert op.load_config(DECL, host=host)['perf'] == raw['perf']
    for bad in ({'fast': True}, {'view_context': 1}, ['view_context']):
        path = tmp_path / 'd.json'
        path.write_text(json.dumps({**raw, 'perf': bad}))
        with pytest.raises(op.Refused, match='perf'):
            op.load_config(path, host='mini')
    path.write_text(json.dumps({**raw, 'perf': {'reuse_deflate': True}, 'search_record': None}))
    with pytest.raises(op.Refused, match='reuse_deflate'):
        op.load_config(path, host='mini')


def test_reuse_deflate_writer_keeps_the_stock_decoded_bytes(tmp_path):
    np = pytest.importorskip('numpy')
    import onpolicy_rows as op
    import search_record as sr

    def payload(seed, n, segments):
        sink = sr.GameSink(seed)
        for d in range(3):
            x = (np.arange(n * 7, dtype=np.float64).reshape(n, 7) / 11 + d + seed).astype(np.float16)
            plan = {'rows': n, 'first_move': 0, 'raw': 0.25, 'road_bias': 0.0, 'log_prior': None, 'final': 0.25}
            sink.emit({'plans': [plan], 'seat': 1, 'chosen': 0}, {'x': x, 'plan': [0] * n, 'weight': [1.0] * n})
        return sr.pack(sink.payload(), 6, segments=segments)

    decoded = []
    for k, segments in enumerate((False, True)):
        results = [{'search': payload(10, 4, segments)}, {'search': None}, {'search': payload(11, 3, segments)}]
        assert all(('x_seg' in r['search']) == segments for r in results if r['search'])
        out = tmp_path / str(k)
        out.mkdir()
        info = op.write_search(out, 'smoke', 0, results, 6)
        paths = op.shard_paths(out / 'smoke-0000', op.SEARCH_FILES)
        with zipfile.ZipFile(paths['search.npz']) as z:
            members = {n: z.read(n) for n in sorted(z.namelist())}
        decoded.append((info, members, gzip.decompress(paths['search.jsonl.gz'].read_bytes())))
    assert decoded[0] == decoded[1]
    with np.load(tmp_path / '1' / 'search' / 'smoke-0000.npz') as z:
        assert z['x'].shape == (21, 7) and z['x'].dtype == np.float16


def test_reuse_deflate_refuses_a_mixed_shard(tmp_path):
    np = pytest.importorskip('numpy')
    import onpolicy_rows as op
    import search_record as sr

    def payload(segments):
        sink = sr.GameSink(1)
        plan = {'rows': 2, 'first_move': 0, 'raw': 0.1, 'road_bias': 0.0, 'log_prior': None, 'final': 0.1}
        sink.emit({'plans': [plan], 'seat': 0, 'chosen': 0},
                  {'x': np.ones((2, 3), np.float16), 'plan': [0, 0], 'weight': [1.0, 1.0]})
        return sr.pack(sink.payload(), 6, segments=segments)
    with pytest.raises(op.Refused, match='mix'):
        op.write_search(tmp_path, 'smoke', 0, [{'search': payload(True)}, {'search': payload(False)}], 6)


def test_r20_record_seat_is_release_20s_own_definition():
    """The generator is Release 20 as served (scripts/openhex_daemon.py ``--release r20``): the same value stem, the
    same planner base and the same counted R14 bridge policy; only the record planner (#571) wraps it."""
    import openhex_daemon as daemon
    from value_swap_seat import FACTORY_BASES, R14_BASE
    raw = json.loads(DECL.read_text())
    stem = raw['selected_seat'].rsplit(':', 1)[1]
    assert stem == daemon.LADDER_VALUE_SWAP['r20']
    assert FACTORY_BASES['make_r16_vp_to_v3_seat'] == daemon.LADDER_SWAP_BASE['r20']
    assert daemon.LADDER_SEATS['r20'][0] == R14_BASE
    src = (ROOT / 'scripts' / 'vpto_perf_v3.py').read_text()
    assert "make_planner(arg, rng, dtype, base=FACTORY_BASES['make_r16_vp_to_v3_seat'])" in src
    assert 'policy_seat(R14_POLICY' in (ROOT / 'scripts' / 'vpto_perf_record_priors.py').read_text()


def test_view_context_is_game_scoped_on_the_record_planner(monkeypatch):
    import types
    import onpolicy_rows as op
    from scripts import vpto_perf_record_priors as rp
    from scripts import vpto_perf_view_context as vc
    installed = []
    monkeypatch.setattr(vc, 'install', lambda net, verify=True: installed.append((net, verify)))
    monkeypatch.setattr(rp, 'make_record_planner', lambda arg, rng, dtype=None: types.SimpleNamespace(net=arg))
    stock = rp.make_record_planner
    with op.view_context_planners():
        assert rp.make_record_planner('n1', None).net == 'n1'
    assert rp.make_record_planner is stock and installed == [('n1', False)]


def test_view_context_scopes_admission_and_play_and_restores(monkeypatch):
    """Codex HOLD @0f42444: the trace qualification (bind_ours_tiles) and every played game build the same rotated
    planners, and the stock factory is back after either path, including on failure."""
    import onpolicy_rows as op
    import scripts.openhex_arena as arena
    from scripts import vpto_perf_record_priors as rp
    stock = rp.make_record_planner
    seen = []
    cfg = {**json.loads(DECL.read_text()), 'seats': {'ours': 'x'}}
    monkeypatch.setattr(arena, 'bind_tiles', lambda config: seen.append(('bind', rp.make_record_planner is not stock)))
    monkeypatch.setattr(op, '_play', lambda task: seen.append(('play', rp.make_record_planner is not stock)) or {})
    op.bind_ours_tiles(cfg)
    op.play((1, 0, {**cfg, 'perf': {'view_context': True}}))
    op.bind_ours_tiles({**cfg, 'perf': {}})
    op.play((1, 0, {**cfg, 'perf': {}}))
    assert seen == [('bind', True), ('play', True), ('bind', False), ('play', False)]
    assert rp.make_record_planner is stock

    def boom(task):
        raise RuntimeError('game failed')
    monkeypatch.setattr(op, '_play', boom)
    with pytest.raises(RuntimeError, match='game failed'):
        op.play((1, 0, {**cfg, 'perf': {'view_context': True}}))
    assert rp.make_record_planner is stock
