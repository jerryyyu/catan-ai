"""Cycle-3 500k declaration (experiments/value-data-r22-500k.json): Release 22's record seat on the native recorder, the
R20 batch's mix and recording, fresh seeds, and exact re-play of recorded games (scripts/replay_table.py)."""
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import onpolicy_rows as op  # noqa: E402

DECL = ROOT / 'experiments' / 'value-data-r22-500k.json'
C2 = ROOT / 'experiments' / 'value-data-r20-500k.json'
C02V = 'checkpoints/value-c02v'


def test_batch_is_the_r20_batch_from_release_22_on_fresh_seeds():
    raw, c2 = json.loads(DECL.read_text()), json.loads(C2.read_text())
    for key in ('stride', 'search_record', 'point', 'world_policy', 'max_actions', 'shard_games', 'seats', 'perf',
                'lineup_cycle', 'goodsettler_accel_runtime', 'tiles_dtype', 'tiles_accel', 'openhex_commit',
                'max_unhealthy_fraction'):
        assert raw[key] == c2[key], key
    assert {k: (v['share'], v['seats']) for k, v in raw['lineups'].items()} == \
        {k: (v['share'], v['seats']) for k, v in c2['lineups'].items()}
    assert raw['hosts'] == {'ultra': {'split': {'train': [30_000_000, 475_000], 'test': [30_475_000, 25_000]}, 'workers': 28}}
    qual = raw['tiles_qualification']
    assert 30_500_000 <= qual['seed'] and qual['seed'] + qual['games'] <= raw['smoke']['seed']
    assert raw['smoke']['games'] == raw['smoke']['shard_games'] == raw['shard_games']


def test_batch_is_ready_on_ultra_only(tmp_path):
    raw = json.loads(DECL.read_text())
    assert raw['status'] == 'ready' and raw['producer'] == op.R22_NATIVE_PRODUCER
    assert op.load_config(DECL, host='ultra')['seats']['ours'] == op.R22_RECORD == raw['selected_seat']
    with pytest.raises(op.Refused, match='--host'):
        op.load_config(DECL, host='mini')
    path = tmp_path / 'd.json'
    path.write_text(json.dumps({**raw, 'status': 'awaiting-owner'}))
    with pytest.raises(op.Refused, match='not ready'):
        op.load_config(path, host='ultra')


def test_record_seat_is_release_22s_own_definition():
    import openhex_daemon as daemon
    from scripts import openhex_arena as oa, r22_record as rr
    from scripts.value_swap_seat import FACTORY_BASES
    assert rr.STEM == daemon.LADDER_VALUE_SWAP['r22'] and rr.ARM == daemon.LADDER_CLOSER_ARM['r22']
    assert oa._swap_seat(op.R22_RECORD) == (C02V, daemon.LADDER_SWAP_BASE['r22']) == \
        (C02V, FACTORY_BASES['make_r16_vp_to_v3_seat'])
    with pytest.raises(oa.AdmissionRefused, match='serves'):
        oa._swap_seat(op.R22_RECORD.replace('c02v', 'c01vm'))
    with pytest.raises(ValueError, match='serves'):
        rr.make_record_planner('checkpoints/value-c01vm', None)


def test_each_native_producer_records_only_its_own_seat(tmp_path):
    path = tmp_path / 'd.json'
    r22, r20 = json.loads(DECL.read_text()), json.loads(C2.read_text())
    for raw, producer, host in ((r22, op.NATIVE_PRODUCER, 'ultra'), (r20, op.R22_NATIVE_PRODUCER, 'mini')):
        path.write_text(json.dumps({**raw, 'status': 'ready', 'record_rows': op.NATIVE_ROWS[1], 'producer': producer}))
        with pytest.raises(op.Refused, match='declared seat'):
            op.load_config(path, host=host)


# ------------------------------------------------------------------------------------------------ recorder check
def _fake_batch(tmp_path, monkeypatch, drift):
    """``recorder_check.main`` with stubbed producer runs; returns (rc, the runs it made, its output folder)."""
    import recorder_check as rc
    runs = []

    def run(cmd, **kw):
        if cmd[0] == 'git':
            return SimpleNamespace(stdout='a' * 40)
        cfg = json.loads(Path(cmd[cmd.index('--config') + 1]).read_text())
        runs.append((cfg['producer'], cfg.get('record_rows'), cmd[cmd.index('--host') + 1]))
        return SimpleNamespace(returncode=2 if drift == 'fails' else 0)

    def outputs(out):
        native = Path(out).name == 'native'
        done = {'counts': {'games': 1000, 'unhealthy': 0, 'truncated': 0}, 'elapsed_s': 200. if native else 250.}
        return {'x': 'changed' if native and drift == 'data' else 'same'}, done
    monkeypatch.setattr(rc.subprocess, 'run', run)
    monkeypatch.setattr(rc, 'outputs', outputs)
    if drift == 'disk':
        monkeypatch.setattr(rc.shutil, 'disk_usage', lambda p: SimpleNamespace(free=79 * 2 ** 30))
    else:
        monkeypatch.setattr(rc.shutil, 'disk_usage', lambda p: SimpleNamespace(free=300 * 2 ** 30))
    out = tmp_path / 'check'
    argv = ['--config', str(DECL), '--host', 'ultra', '--workers', '28', '--out', str(out)]
    return rc.main(argv), runs, out, lambda: rc.main(argv)


def test_recorder_check_runs_at_every_start(tmp_path, monkeypatch):
    import recorder_check as rc
    code, runs, out, again = _fake_batch(tmp_path, monkeypatch, None)
    assert code == 0 and runs == [(op.PRODUCER, None, 'ultra'), (op.R22_NATIVE_PRODUCER, op.NATIVE_ROWS[1], 'ultra')]
    saved = json.loads(next(out.glob('*/result.json')).read_text())
    assert saved['native_speedup'] == 1.25 and saved['games_per_hour'] == {'plain': 14400, 'native': 18000}
    # Codex HOLD @054f445: an earlier result, even one naming this commit and host, never replaces the check
    (out / 'PASS.json').write_text(json.dumps({**saved, 'run': 'missing', 'differ': ['x']}))
    monkeypatch.setattr(rc.time, 'strftime', lambda fmt: 'later')
    assert again() == 0 and len(runs) == 4


@pytest.mark.parametrize('drift, code', [('data', 3), ('fails', 2), ('disk', 2)])
def test_recorder_check_stops_the_batch(tmp_path, monkeypatch, drift, code):
    got, runs, out, _ = _fake_batch(tmp_path, monkeypatch, drift)
    assert got == code and len(runs) == {'data': 2, 'fails': 1, 'disk': 0}[drift]


def test_a_stale_pass_cannot_let_differing_recorders_through(tmp_path, monkeypatch):
    import platform
    out = tmp_path / 'check'
    out.mkdir()
    ident = {'head': 'a' * 40, 'config_sha256': op.file_sha(DECL), 'hostname': platform.node(), 'workers': 28}
    (out / 'PASS.json').write_text(json.dumps({**ident, 'run': 'missing', 'differ': []}))
    got, runs, _, _ = _fake_batch(tmp_path, monkeypatch, 'data')
    assert got == 3 and len(runs) == 2


# ------------------------------------------------------------------------------------------------ re-play
def _card(name):
    return type('Resource', (), {'value': name})()


def test_logged_steals_replace_only_resource_draws():
    from scripts.replay_table import LoggedSteals
    wood = _card('wood')
    hand = [_card('ore'), wood, wood]
    deck = [SimpleNamespace(value='knight'), SimpleNamespace(value='monopoly')]
    for seed in range(20):
        rng, plain = LoggedSteals(random.Random(seed), ['wood']), random.Random(seed)
        drawn = plain.choice(hand)
        assert rng.choice(hand).value == 'wood' and rng.corrected == (drawn.value != 'wood')
        assert rng.choice(deck) is plain.choice(deck) and rng.randint(1, 6) == plain.randint(1, 6)   # same later draws
        with pytest.raises(ValueError, match='more often'):
            rng.choice(hand)
    with pytest.raises(ValueError, match='not in'):
        LoggedSteals(random.Random(0), ['brick']).choice(hand)


def test_replay_rebuilds_every_seats_view_from_a_saved_game():
    from tools.openhex.client import REFERENCE, LocalTable
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('needs local OpenHex')
    from arena_value_rows import replay_from_table
    from scripts import replay_table as rt
    from tools.openhex.arena import NativeRandomBot
    table = LocalTable(30990050, max_actions=20000)
    table.client(table.colors[0]).enable_events()
    table.seats = {c: NativeRandomBot(table, c, i) for i, c in enumerate(table.colors)}
    seen, submit = [], table.submit

    def views(t):
        return [json.dumps([t.view(c), t.client(c).get_events(0)], sort_keys=True) for c in t.colors]

    def recording(color, action):
        seen.append(views(table))
        return submit(color, action)
    table.submit = recording
    if table.play()['winner'] is None:
        pytest.skip('unfinished random game')
    replay = json.loads(json.dumps(replay_from_table(table, 30990050, ['r'] * 4), sort_keys=True))
    again = rt.open_table(replay)
    for entry, want in zip(replay['actionLog'], seen, strict=True):
        assert views(again) == want
        rt.step(again, entry)
    rt.finish(again, replay)


# ------------------------------------------------------------------------------------------------ native (weights)
@pytest.mark.skipif(os.environ.get('CATAN_ENGINE') != 'cython' or os.environ.get('CATAN_TILES_ACCEL') != '1'
                    or not (ROOT / f'{C02V}.npz').exists(), reason='needs Cython, Accelerate and local weights')
def test_native_recorder_keeps_release_22s_moves_and_records(monkeypatch):
    """Plain, view-context and both native planners play the screened arm C game and write the same records, in a game
    where the closer, denial, stop8 and value discards all fire."""
    import contextlib
    import hashlib
    from catan_ai.arena_tiles import ENV
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import r20_closer_dc as cd, r22_record as rr, search_record as sr
    monkeypatch.setenv(ENV, 'float32')
    seed = 23899990

    def play(scope):
        sink = sr.GameSink(seed)
        monkeypatch.setattr(sr, 'SINK', sink)
        with scope:
            bots = [sr.install(rr.make_record_planner(rr.STEM, random.Random(seed * 17 + i + 1)), prior_fill=.1)
                    for i in range(4)]
        game, digest = Game.new([f'value-swap-{i}' for i in range(4)], seed), hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            s = game.current
            action = bots[s].choose(Observation.for_policy(game, s, bots[s]), s)
            digest.update(json.dumps([s, action], sort_keys=True).encode())
            game.apply(s, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        payload = sink.payload()
        records = [payload.pop('lines'), {k: v.tobytes() for k, v in payload.items()}]
        return digest.hexdigest(), records, bots

    trace, records, bots = play(contextlib.nullcontext())
    assert trace == cd.traces(C02V, seed, 1, 'float32', 'C')[0]
    for rule in ('closer_acts', 'denial_offer_calls', 'stop8_calls', 'dc_decisions'):
        assert sum(b.cd_stats[rule] for b in bots) > 0, rule
    for mode in (None, *op.NATIVE_ROWS):
        got, same, natives = play(op.view_context_planners(mode))
        assert got == trace and same == records, mode
        assert natives[0].admission_identity()['closer_dc'] == bots[0].admission_identity()['closer_dc']


def test_a_launch_tree_gets_every_opponent_the_batch_loads():
    """The producer probes GoodSettler and catanrl at every start, so the prepared tree must link both."""
    import prepare_screen_clone as prep
    raw = json.loads(DECL.read_text())
    assert prep.uses_goodsettler(raw) and prep.uses_goodsettler_accel(raw)
    assert prep.catanrl_variants(raw) == ['openhex-v2-tight-batch']
    assert {'value-c02v', 'u158', 'value_tiles_va_t12s', 'value_tiles_va_t9'} <= set(prep.required_stems(raw))
    assert 'value_tiles_va_p1' in prep.required_stems(raw)
