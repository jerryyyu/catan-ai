"""The second-table measurement: its declaration, the from-scratch opponent's checks, the run without a gate, and the reader."""
import copy
import itertools
import json
import math
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import openhex_arena as oa, second_table as st  # noqa: E402
from tools.openhex import arena, scratch_opponent as so  # noqa: E402

CFG = json.loads((ROOT / 'experiments/second-table.json').read_text())
SCR = oa.SCRATCH_SEAT + 'indep-v1'


# ------------------------------------------------------------------------------------------------ declaration
def test_four_releases_meet_the_same_opponents_on_the_same_boards():
    from scripts import openhex_daemon as daemon
    arena.validate_config(CFG)
    by = {}
    for m in CFG['matchups']:
        lineup, release = m['name'].split('--')
        by.setdefault(lineup, {})[release] = m
    assert sorted(x for t in CFG['tables'].values() for x in t) == sorted(by)
    assert all(list(v) == CFG['releases'] == ['r19', 'r22', 'r23', 'r24'] for v in by.values())
    assert all(len({json.dumps(m['opponents']) for m in v.values()}) == 1 for v in by.values())
    mixed = [by[x]['r19']['opponents'] for x in CFG['tables']['mixed']]
    assert all(len(set(o)) == 3 and sum('goodsettler' in s for s in o) <= 1 for o in mixed)
    assert {s: sum(s in o for o in mixed) for o in mixed for s in o} == dict.fromkeys({s for o in mixed for s in o}, 3)
    assert len({s for o in mixed for s in o}) == 4 and len(set(by['gs3']['r19']['opponents'])) == 1
    seats = {r: by['gs3'][r]['candidate'] for r in CFG['releases']}
    assert [seats[r].rsplit(':', 1)[1] for r in seats] == [daemon.LADDER_VALUE_SWAP[r] for r in seats]
    assert (oa._closer_arm(seats['r22']), oa._closer_arm(seats['r23'])) == (daemon.LADDER_CLOSER_ARM['r22'], daemon.LADDER_CLOSER_ARM['r23'])
    assert oa._look(seats['r24']) == daemon.LADDER_CLOSER_ARM['r24'] and oa._closer_arm(seats['r19']) is None
    assert 'gates' not in CFG and 'power' not in CFG


def test_seeds_are_fresh_and_the_interval_is_as_stated():
    from scripts import check_seed_blocks
    (first, n), q = CFG['seeds'], CFG['tiles_qualification']
    assert q['seed'] == first + 4 * n
    assert check_seed_blocks.overlaps(first, q['seed'] + q['games'] - 1, tree=ROOT, own=('second-table.json',))[1] == []
    m = CFG['measurement']
    se = m['sigma'] / math.sqrt(4 * n)
    assert 100 * st.Z95 * se == pytest.approx(0.7, abs=.01)
    assert 0.79 < 1 - _phi(st.Z95 - m['effect'] / se) < 0.82


def _phi(z):
    return .5 * (1 + math.erf(z / math.sqrt(2)))


# ------------------------------------------------------------------------------------------------ the opponent
def _install(tmp_path, monkeypatch, **change):
    home = tmp_path / 'home' / 'bot'
    home.mkdir(parents=True)
    files = {'net.bin': b'net', 'scratch_seat.py': b'seat = 1\n', 'libagent.dylib': b'lib'}
    for name, raw in files.items():
        (home / name).write_bytes(raw)
    sha = {k: so._sha(home / k) for k in files}
    (home / 'BUILD.json').write_text(json.dumps({'commit': 'c' * 40, 'library_sha256': sha['libagent.dylib']}))
    pin = {'commit': 'c' * 40, 'net_sha256': sha['net.bin'], 'seat_sha256': sha['scratch_seat.py'], 'options': 'cap=6,likely=1', **change}
    (tmp_path / 'pins.json').write_text(json.dumps({'bot': pin}))
    monkeypatch.setattr(so, 'HOME', tmp_path / 'home')
    monkeypatch.setattr(so, 'PINS', tmp_path / 'pins.json')
    return home, sha


def test_opponent_refuses_anything_but_its_pinned_files_and_the_playout_network(tmp_path, monkeypatch):
    from scripts import lookahead
    assert so.PLAYOUT_NET == lookahead.NET_SHA256
    home, sha = _install(tmp_path, monkeypatch)
    assert so.identity('bot')['net_sha256'] == sha['net.bin']
    with pytest.raises(ValueError, match='unknown'):
        so.identity('other')
    monkeypatch.setattr(so, 'PLAYOUT_NET', sha['net.bin'])
    with pytest.raises(ValueError, match='playout network'):
        so.identity('bot')
    monkeypatch.undo()
    for name, match in (('net.bin', 'differs'), ('scratch_seat.py', 'differs'), ('libagent.dylib', 'not built')):
        d = tmp_path / name
        home, _ = _install(d, monkeypatch)
        (home / name).write_bytes(b'other')
        with pytest.raises(ValueError, match=match):
            so.identity('bot')
        (home / name).unlink()
        with pytest.raises(ValueError, match='missing'):
            so.identity('bot')


# ------------------------------------------------------------------------------------------------ the run without a gate
def test_measurement_admission_has_no_gate_and_seals_its_own_numbers(monkeypatch):
    cfg = {k: v for k, v in CFG.items() if not k.startswith('tiles_')}
    seen = {}

    def admit(config):
        seen.update(config)
        arena.check_power(config)   # the pinned check passes
        return {'policies': {}, 'power': 'planning'}
    monkeypatch.setattr(oa, 'admit', admit)
    monkeypatch.setattr(oa, 'admit_goodsettler_accel', lambda c: (c, {}))
    monkeypatch.setattr(so, 'identity', lambda name: {'name': name})
    record = oa.admit_with_tiles(cfg)
    assert record['power'] == {'measurement': CFG['measurement']} and record['policies'] == {SCR: {'scratch': {'name': 'indep-v1'}}}
    assert not any(SCR in m['opponents'] for m in seen['matchups']) and seen['gates'][0]['field'] == 'not-a-gate'
    for bad in ({'gates': [{}]}, {'power': {'power': .8}}, {'role': 'x'}, {'measurement': {'effect': .01}}):
        with pytest.raises(arena.AdmissionRefused, match='measurement'):
            oa.measurement_admission({**cfg, **bad})


def test_from_scratch_seat_only_as_an_opponent_in_a_measurement(monkeypatch):
    monkeypatch.setattr(so, 'identity', lambda name: {'name': name})
    with pytest.raises(arena.AdmissionRefused, match='only as an opponent'):
        oa.admit_scratch({k: v for k, v in CFG.items() if k != 'measurement'})
    with pytest.raises(arena.AdmissionRefused, match='only as an opponent'):
        oa.admit_scratch({**CFG, 'matchups': [{'name': 'x', 'candidate': SCR, 'opponents': ['native:random'] * 3}]})
    plain = {'matchups': [{'name': 'x', 'candidate': 'a', 'opponents': ['b'] * 3}]}
    assert oa.admit_scratch(plain) == (plain, {})


def test_a_measurement_has_no_verdict(tmp_path, capsys):
    assert oa.main(['--verdict', str(ROOT / 'experiments/second-table.json'), str(tmp_path)]) == 2
    assert 'no gate' in capsys.readouterr().err


def test_catanrl_times_are_summed_at_a_table_with_other_outside_bots():
    crl = {'poll_ms': [1.0, 3.0], 'upstream_ms': [.5]}
    rows = [{'plugin_diagnostics': {'1': crl, '2': {'runtime': {}}, '3': {'scratch': {}, 'errors': 0}}}, {}]
    with pytest.raises(KeyError):
        arena.external_poll_summary(rows)
    only = [{'plugin_diagnostics': {'1': crl}}, {}]
    assert oa.catanrl_poll_summary(rows) == arena.external_poll_summary(only) == oa.catanrl_poll_summary(only)


# ------------------------------------------------------------------------------------------------ the reader
RATE = {'r19': .20, 'r22': .30, 'r23': .32, 'r24': .33}


def _world(n=160, rate=lambda lineup, release: RATE[release]):
    cfg = {**copy.deepcopy(CFG), 'seeds': [1000, n]}
    runtime = {'accelerate': True, **{k: 'x' for k in oa.GOODSETTLER_ACCEL_IDENTITY}}
    policies = {'plugin:tools.openhex.goodsettler_accel:make:uniform': {'goodsettler_accel': runtime}, SCR: {'scratch': {'name': 'indep-v1'}}}
    source, out = {'head': 'h', 'dirty': False}, {}
    for m in cfg['matchups']:
        lineup, release = m['name'].split('--')
        rows = []
        for seed, rot in itertools.product(range(1000, 1000 + n), range(4)):
            seats = arena.seat_assignment([m['candidate'], *m['opponents']], rot)
            won = random.Random(f'{seed}{rot}{lineup if lineup == "gs3" else ""}').random() < rate(lineup, release)
            rows.append({'seed': seed, 'rotation': rot, 'seats': seats, 'candidate_won': won, 'winner_position': rot if won else (rot + 1) % 4,
                         'crash': None, 'truncated': False, 'healthy': True, 'turns': 70, 'rejected': [0] * 4, 'bridge_errors': [0] * 4,
                         'fallbacks': [0] * 4, 'defaults': [0] * 4, 'audit_failures': 0,
                         'plugin_diagnostics': {str(p): {'runtime': runtime if 'goodsettler' in s else {'name': 'indep-v1'}}
                                                for p, s in enumerate(seats) if 'goodsettler' in s or s == SCR}})
        out[m['name']] = {'kind': 'openhex-arena', 'config': cfg, 'matchup': {k: m[k] for k in ('name', 'candidate', 'opponents')},
                          'seeds': cfg['seeds'], 'shard': [0, 1], 'source': source, 'admission': {'policies': policies}, 'per_game': rows,
                          **arena.summarize(rows)}
    return cfg, out


def _resum(receipt):
    receipt.update(arena.summarize([{**r, 'healthy': arena.row_healthy(r)} for r in receipt['per_game']]))


def test_reader_recovers_the_order_and_pairs_by_board():
    cfg, world = _world()
    got = st.read(cfg, world.__getitem__)
    mixed = got['tables']['mixed']
    assert got['order'] == {'mixed': ['r24', 'r23', 'r22', 'r19'], 'gs3': ['r24', 'r23', 'r22', 'r19']}
    assert mixed['boards'] == 160 and mixed['games_per_release'] == 2560 and got['void_boards'] == {'mixed': [], 'gs3': []}
    a, b = ([sum(r['candidate_won'] for x in cfg['tables']['mixed'] for r in world[f'{x}--{rel}']['per_game'] if r['seed'] == s) / 16
             for s in range(1000, 1160)] for rel in ('r19', 'r22'))
    want = 100 * (sum(b) - sum(a)) / 160
    d = mixed['differences']['r19->r22']
    assert d['points'] == pytest.approx(want) and d['ci95'][0] < want < d['ci95'][1] and d['one_sided_95'] < want
    # line-ups that repeat each other add no information: the interval must not shrink with their number
    one = mixed['by_lineup']['gs-crl-r14']['steps']['r19->r22']
    assert d['se'] == pytest.approx(one['se'])
    assert len(mixed['differences']) == 6 and got['would_pass_screen_bar_at_mixed']['r19->r22'] is True


def test_reader_sees_tables_that_disagree():
    cfg, world = _world(n=400, rate=lambda lineup, r: .2 if lineup == 'gs3' and r == 'r22' else RATE[r])
    got = st.read(cfg, world.__getitem__)
    step = got['mixed_gain_minus_gs_gain']['r19->r22']
    assert got['tables_disagree'] and step['disagree'] and step['points'] == pytest.approx(10, abs=4)


def test_a_catanrl_crash_voids_the_board_for_every_release_and_other_faults_stop_the_reading():
    cfg, world = _world(n=130)
    clean = st.read(cfg, world.__getitem__)
    row = world['gs-crl-r14--r22']['per_game'][8]   # board 1002
    row.update(crash='RuntimeError: ReplayError: no deal of the unseen development cards fits', healthy=False, candidate_won=True)
    _resum(world['gs-crl-r14--r22'])
    got = st.read(cfg, world.__getitem__)
    assert got['void_boards'] == {'mixed': [1002], 'gs3': []}
    assert got['tables']['mixed']['boards'] == 129 and got['tables']['gs3'] == clean['tables']['gs3']
    for r in cfg['releases']:   # the board is gone for all, not only for the release it hit
        left = [x['candidate_won'] for n in cfg['tables']['mixed'] for x in world[f'{n}--{r}']['per_game'] if x['seed'] != 1002]
        assert got['tables']['mixed']['win_share'][r] == pytest.approx(100 * sum(left) / len(left))
    known = row['crash']
    for change in ({'rejected': [1, 0, 0, 0]}, {'bridge_errors': [0, 1, 0, 0]}, {'audit_failures': 1}, {'truncated': True}):   # Codex HOLD @0606de3
        row.update(change)
        _resum(world['gs-crl-r14--r22'])
        with pytest.raises(st.Refused, match='explain it first'):
            st.read(cfg, world.__getitem__)
        row.update(crash=known, rejected=[0] * 4, bridge_errors=[0] * 4, audit_failures=0, truncated=False)
    _resum(world['gs-crl-r14--r22'])
    assert st.read(cfg, world.__getitem__)['void_boards'] == {'mixed': [1002], 'gs3': []}
    for change in ({'crash': 'RuntimeError: other'}, {'crash': None, 'rejected': [1, 0, 0, 0]}, {'crash': None, 'healthy': True, 'truncated': True}):
        row.update({'rejected': [0] * 4, 'truncated': False, 'healthy': False, **change})
        _resum(world['gs-crl-r14--r22'])
        with pytest.raises(st.Refused, match='explain it first'):
            st.read(cfg, world.__getitem__)


def test_reader_refuses_mixed_up_or_unsealed_receipts():
    cfg, world = _world(n=8)

    def broken(name, change):
        w = {**world, name: copy.deepcopy(world[name])}
        change(w[name])
        return w.__getitem__
    other = {'head': 'other', 'dirty': False}
    for change, match in ((lambda r: r.update(source=other), 'admission or source'),
                          (lambda r: r.update(config={**cfg, 'seeds': [0, 8]}), 'another declaration'),
                          (lambda r: r['per_game'].pop(), 'summary totals'),
                          (lambda r: r.update(crashes=3), 'totals'),
                          (lambda r: r['per_game'][0]['plugin_diagnostics'].update({'2': {'runtime': {'name': 'x'}}}), 'sealed|runtime')):
        with pytest.raises((st.Refused, arena.PairingRefused), match=match):
            st.read(cfg, broken('gs-scr-r14--r23', change))
    with pytest.raises(st.Refused, match='only a part'):
        st.read(cfg, broken('gs3--r19', lambda r: r.update(shard=[0, 64])))
    dirty = {k: {**v, 'source': {'head': 'h', 'dirty': True}} for k, v in world.items()}
    with pytest.raises(st.Refused, match='uncommitted'):
        st.read(cfg, dirty.__getitem__)
    for k in world:
        world[k] = {**world[k], 'matchup': world['gs3--r19']['matchup']}
    with pytest.raises(arena.PairingRefused):
        st.read(cfg, world.__getitem__)
