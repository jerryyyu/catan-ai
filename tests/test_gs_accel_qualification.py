"""Qualification of the C++/Accelerate GoodSettler backend (#481) as an arena opponent.

* spec parsing: the accel seat is its own spec, never matched as the PyTorch seat (and vice versa);
* admission (scripts/openhex_arena.admit_goodsettler_accel): argument 'uniform' only, opponents only, the declared
  binary and source sha256, Accelerate linked, pinned GoodSettler source/weights; refused without a PASS
  qualification record unless it is the qualification's own equivalence config; identity sealed per spec;
* receipts: every accel position of every game must report the sealed identity (check_goodsettler_rows);
* declarations: seeds, bars and power recompute; the declared source sha is the committed C++ source;
* runner: parity bar, first-divergence analysis, the TOST and the verdict's refusals;
* smoke (local GoodSettler install only): the accel seat replays a GS x 4 game identically."""
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import NormalDist
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import gs_accel_qualify as q  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from tools.openhex.arena import AdmissionRefused, PairingRefused, parse_seat  # noqa: E402

QCFG = ROOT / 'experiments' / 'gs-accel-qualification.json'
ECFG = ROOT / 'experiments' / 'gs-accel-equivalence.json'
STOCK, ACCEL = q.STOCK, q.ACCEL
BIN = '7602641203b7fe9ce372a3a79c40401eb80a80ae5f6a3f2b1f49024cb6692981'
SRC = '1aa679051fced52b59e7b12f898f4224fca43d9b57acc29b896fc991a691b5a8'
IDENT = {'backend': 'accel-fp32', 'source': '4242928e2deba104fbcba6a7f01c069d6bb9ec54',
         'weights_sha256': '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07',
         'config_sha256': 'f1ebb4b77bf265d2b076b63fabc534e8421b8701242641ded4c5330a8bc9e220',
         'engine_sha256': 'e' * 64, 'accel_source_sha256': SRC, 'accel_binary_sha256': BIN, 'accelerate': True,
         'threads': 1}
STOCK_IDENT = {'source': '4242928e2deba104fbcba6a7f01c069d6bb9ec54', 'threads': 1, 'torch': '2.5.1',
               'numpy': '2.2.6', 'engine_sha256': 'e' * 64,
               'weights_sha256': '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'}


def _ecfg():
    return json.loads(ECFG.read_text())


def _qcfg():
    return json.loads(QCFG.read_text())


def _fake(monkeypatch, **changes):
    from tools.openhex import goodsettler_accel
    ident = {k: v for k, v in dict(IDENT, **changes).items() if v is not None}
    monkeypatch.setattr(goodsettler_accel, 'runtime', lambda pid: type('R', (), {'identity': ident})())
    return ident


def _screen(cfg=None):
    """A future screen (not the qualification) seating the accel backend."""
    cfg = dict(cfg or _ecfg(), name='some-gs-screen')
    cfg['goodsettler_accel_runtime'] = {'binary_sha256': BIN, 'source_sha256': SRC}
    return cfg


# ------------------------------------------------------------------------------------------- spec parsing
def test_accel_spec_parses_as_its_own_seat():
    assert parse_seat(ACCEL) == {'kind': 'plugin', 'module': 'tools.openhex.goodsettler_accel', 'factory': 'make',
                                 'arg': 'uniform'}
    cfg = _ecfg()
    assert cli._goodsettler_accel_seats(cfg) == [ACCEL]
    assert cli._goodsettler_seats(cfg) == [STOCK]   # the PyTorch prefix never captures the accel module
    assert cli._goodsettler_accel_seats({'matchups': [{'candidate': 'x', 'opponents': [STOCK] * 3}]}) == []


# ------------------------------------------------------------------------------------------- admission
def test_qualifying_run_seals_the_accel_identity(monkeypatch):
    ident = _fake(monkeypatch)
    rest, sealed = cli.admit_goodsettler_accel(_ecfg(), qualified=dict)
    assert sealed == {ACCEL: {'goodsettler_accel': ident, 'variant': 'uniform', 'qualification': 'qualifying'}}
    assert [m['opponents'] for m in rest['matchups']] == [[], [STOCK] * 3]
    assert cli.admit_goodsettler_accel({**_ecfg(), 'role': 'smoke'}) == ({**_ecfg(), 'role': 'smoke'}, {})


@pytest.mark.parametrize('change, match', [
    ({'accel_binary_sha256': 'f' * 64}, 'binary_sha256 f+ is not the declared'),
    ({'accel_source_sha256': 'f' * 64}, 'source_sha256 f+ is not the declared'),
    ({'accelerate': False}, 'not linked against Accelerate'),
    ({'accelerate': None}, 'not linked against Accelerate'),
    ({'weights_sha256': 'f' * 64}, 'weights_sha256 f+ is not the pinned'),
    ({'source': 'f' * 40}, 'source f+ is not the pinned'),
    ({'engine_sha256': None}, 'lacks'),
    ({'threads': 4}, 'threads 4'),
])
def test_accel_identity_mismatch_is_refused(monkeypatch, change, match):
    _fake(monkeypatch, **change)
    with pytest.raises(AdmissionRefused, match=match):
        cli.admit_goodsettler_accel(_ecfg(), qualified=dict)


def test_accel_admission_refuses_other_seats_and_undeclared_builds(monkeypatch):
    _fake(monkeypatch)
    cfg = _ecfg()
    online = json.loads(json.dumps(cfg).replace(ACCEL, ACCEL.replace(':uniform', ':online')))
    with pytest.raises(AdmissionRefused, match='only the validated accel GoodSettler seat'):
        cli.admit_goodsettler_accel(online, qualified=dict)
    swapped = dict(cfg, matchups=[dict(cfg['matchups'][0], candidate=ACCEL, opponents=[STOCK] * 3)])
    with pytest.raises(AdmissionRefused, match='only as an opponent'):
        cli.admit_goodsettler_accel(swapped, qualified=dict)
    undeclared = dict(cfg, goodsettler_accel_runtime={'purpose': 'qualification'})
    with pytest.raises(AdmissionRefused, match='declares goodsettler_accel_runtime.binary_sha256'):
        cli.admit_goodsettler_accel(undeclared, qualified=dict)

    def broken(pid):
        raise ValueError('GoodSettler accel binary differs from its local build receipt')
    from tools.openhex import goodsettler_accel
    monkeypatch.setattr(goodsettler_accel, 'runtime', broken)
    with pytest.raises(AdmissionRefused, match='differs from its local build receipt'):
        cli.admit_goodsettler_accel(cfg, qualified=dict)


def test_screens_need_a_pass_record_for_the_exact_binary(monkeypatch, tmp_path):
    ident = _fake(monkeypatch)
    with pytest.raises(AdmissionRefused, match='no PASS qualification'):
        cli.admit_goodsettler_accel(_screen(), qualified=dict)
    record = tmp_path / 'q.json'
    record.write_text(json.dumps({'qualified': [{'binary_sha256': 'f' * 64, 'verdict': 'PASS'},
                                                {'binary_sha256': BIN, 'verdict': 'FAIL'}]}))
    with pytest.raises(AdmissionRefused, match='no PASS qualification'):
        cli.admit_goodsettler_accel(_screen(), qualified=lambda: cli.qualified_accel_binaries(record))
    record.write_text(json.dumps({'qualified': [{'binary_sha256': BIN, 'verdict': 'PASS',
                                                 'verdict_sha256': 'a' * 64}]}))
    _, sealed = cli.admit_goodsettler_accel(_screen(), qualified=lambda: cli.qualified_accel_binaries(record))
    assert sealed[ACCEL]['goodsettler_accel'] == ident and sealed[ACCEL]['qualification'].startswith('qualified')
    # only the equivalence config the qualification names may claim purpose 'qualification'
    impostor = dict(_screen(), goodsettler_accel_runtime=dict(_ecfg()['goodsettler_accel_runtime']))
    with pytest.raises(AdmissionRefused, match="not the qualification's canonical equivalence declaration"):
        cli.admit_goodsettler_accel(impostor, qualified=dict)



def test_committed_registry_admits_only_the_qualified_binary(monkeypatch):
    """The committed record (gs-accel-qual-v1 PASS) admits BIN for a non-qualification screen; any other sha is
    still refused, even when the screen declares that other build consistently."""
    registry = cli.qualified_accel_binaries()
    assert set(registry) == {BIN}
    rec = registry[BIN]
    assert rec['verdict'] == 'PASS' and rec['accel_source_sha256'] == SRC
    assert rec['parity_config_sha256'] == sha256(QCFG.read_bytes()).hexdigest()
    assert all(len(h) == 64 for h in [rec['verdict_sha256'], *rec['receipts'].values()])
    ident = _fake(monkeypatch)
    _, sealed = cli.admit_goodsettler_accel(_screen())
    assert sealed[ACCEL]['goodsettler_accel'] == ident
    assert sealed[ACCEL]['qualification'] == f'qualified ({rec["verdict_sha256"][:12]})'
    other = 'd' * 64
    _fake(monkeypatch, accel_binary_sha256=other)
    cfg = _screen()
    cfg['goodsettler_accel_runtime'] = {'binary_sha256': other, 'source_sha256': SRC}
    with pytest.raises(AdmissionRefused, match='no PASS qualification'):
        cli.admit_goodsettler_accel(cfg)

def _seeds(cfg):
    cfg['seeds'] = [cfg['seeds'][0] + 50_000, cfg['seeds'][1]]


def _lineup(cfg):
    cfg['matchups'][1]['candidate'] = 'plugin:scripts.value_swap_seat:make_r16_vplace_seat:checkpoints/value-t15c'


def _runtime(cfg):
    cfg['goodsettler_accel_runtime']['rule'] = 'edited'


def _extra(cfg):
    cfg['matchups'].append(dict(cfg['matchups'][0], name='gsq-accel-2'))


@pytest.mark.parametrize('alter', [_seeds, _lineup, _runtime, _extra])
def test_an_altered_copy_of_the_equivalence_declaration_is_refused(monkeypatch, alter):
    """Codex HOLD on #520 @8485a64: the same name and purpose with other seeds (or any other change) sealed an
    unqualified binary as 'qualifying'. Only the canonical file, unchanged, is exempt."""
    _fake(monkeypatch)
    cfg = _ecfg()
    alter(cfg)
    assert cfg['name'] == 'gs-accel-equivalence' and cfg['goodsettler_accel_runtime']['purpose'] == 'qualification'
    with pytest.raises(AdmissionRefused, match='canonical equivalence declaration'):
        cli.admit_goodsettler_accel(cfg, qualified=lambda: {})
    from tools.openhex import goodsettler
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: type('W', (), {'identity': STOCK_IDENT})())
    monkeypatch.setattr(cli, 'bind_tiles', lambda config: None)
    monkeypatch.setattr(cli, 'admit', lambda config: {'policies': {}})
    with pytest.raises(AdmissionRefused, match='canonical equivalence declaration'):
        cli.admit_with_tiles(cfg)


def test_admit_with_tiles_seals_both_backends(monkeypatch):
    from tools.openhex import goodsettler
    ident = _fake(monkeypatch)
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: type('W', (), {'identity': STOCK_IDENT})())
    seen = []
    monkeypatch.setattr(cli, 'bind_tiles', lambda config: None)
    monkeypatch.setattr(cli, 'admit', lambda config: seen.append(config) or {'policies': {'x': {'artifact': 'value'}}})
    record = cli.admit_with_tiles(_ecfg())
    assert record['policies'][STOCK] == {'goodsettler': STOCK_IDENT}
    assert record['policies'][ACCEL]['goodsettler_accel'] == ident
    (rest,) = seen
    assert [m['opponents'] for m in rest['matchups']] == [[], []]


# ------------------------------------------------------------------------------------------- receipts
def _receipt(name, drift=None, sealed=None):
    from tools.openhex.arena import seat_assignment
    cfg = _ecfg()
    m = next(x for x in cfg['matchups'] if x['name'] == name)
    specs = [m['candidate'], *m['opponents']]
    rows = []
    for seed in cfg['seeds'][0], cfg['seeds'][0] + 1:
        for r in range(4):
            seats = seat_assignment(specs, r)
            diag = {str(p): {'runtime': dict(IDENT if spec == ACCEL else STOCK_IDENT)}
                    for p, spec in enumerate(seats) if spec in (ACCEL, STOCK)}
            row = {'seed': seed, 'rotation': r, 'seats': seats, 'plugin_diagnostics': diag}
            if drift is not None:
                drift(row)
            rows.append(row)
    policies = {ACCEL: {'goodsettler_accel': dict(sealed or IDENT)}, STOCK: {'goodsettler': dict(STOCK_IDENT)}}
    return {'config': cfg, 'matchup': {'name': name, 'candidate': m['candidate'], 'opponents': m['opponents']},
            'admission': {'policies': policies}, 'per_game': rows}


def _binary(row):
    for d in row['plugin_diagnostics'].values():
        if d['runtime'].get('backend') == 'accel-fp32':
            d['runtime']['accel_binary_sha256'] = 'f' * 64


def test_accel_rows_must_report_the_seal():
    cli.check_goodsettler_rows(_receipt('gsq-accel'))
    cli.check_goodsettler_rows(_receipt('gsq-stock'))
    with pytest.raises(PairingRefused, match='accel_binary_sha256'):
        cli.check_goodsettler_rows(_receipt('gsq-accel', drift=_binary))
    with pytest.raises(PairingRefused, match='lacks Accelerate'):
        cli.check_goodsettler_rows(_receipt('gsq-accel', sealed=dict(IDENT, accelerate=False)))
    unsealed = _receipt('gsq-accel')
    unsealed['admission']['policies'].pop(ACCEL)
    with pytest.raises(PairingRefused, match='no sealed GoodSettler identity'):
        cli.check_goodsettler_rows(unsealed)


# ------------------------------------------------------------------------------------------- declarations
def test_declarations_are_consistent_and_fresh():
    from scripts import check_seed_blocks
    qc, ec = _qcfg(), _ecfg()
    assert q.load(QCFG)[0] == qc and qc['status'] == ec['status'] == 'ready'
    assert qc['runtime']['source_sha256'] == SRC == sha256((ROOT / 'tools/openhex/goodsettler_accel.cpp')
                                                           .read_bytes()).hexdigest()
    assert qc['runtime']['binary_sha256'] == ec['goodsettler_accel_runtime']['binary_sha256'] == BIN
    assert ec['goodsettler_accel_runtime']['source_sha256'] == SRC
    from tools.openhex import goodsettler_accel
    assert qc['runtime']['weights_sha256'] == goodsettler_accel.WEIGHTS_SHA256
    assert qc['equivalence']['config'] == 'experiments/gs-accel-equivalence.json'
    assert qc['equivalence']['seeds'] == ec['seeds'] and ec['analysis'] == {'alpha': 0.05, 'variance_floor': 0.10}
    r18 = 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c'
    assert {m['name']: (m['candidate'], m['opponents']) for m in ec['matchups']} == {
        'gsq-accel': (r18, [ACCEL] * 3), 'gsq-stock': (r18, [STOCK] * 3)}
    assert qc['equivalence']['seat'] == r18
    p0, pn = qc['parity']['seeds']
    e0, en = ec['seeds']
    t0 = ec['tiles_qualification']['seed']
    s0, sn = qc['smoke']['seeds']
    assert (p0, pn, e0, en, t0, s0) == (18900000, 1024, 18904096, 1024, 18908192, 18908200)
    assert e0 == p0 + 4 * pn and t0 == e0 + 4 * en and s0 >= t0 + 8
    assert qc['split']['parity_reserved_x4'] == [p0, 4 * pn]
    _, hits = check_seed_blocks.overlaps(p0, s0 + sn - 1, tree=ROOT,
                                         own=('gs-accel-qualification.json', 'gs-accel-equivalence.json'))
    assert hits == []


def test_parity_bar_power_recomputes():
    par = _qcfg()['parity']
    assert par['bar'] == {'max_divergent': 10, 'max_unhealthy': 0} and par['determinism_replay'] == 64
    for d in ('0.001', '0.002', '0.005', '0.01', '0.015', '0.02'):
        p = sum(comb(1024, i) * float(d) ** i * (1 - float(d)) ** (1024 - i) for i in range(11))
        assert round(p, 4) == par['power'][f'pass_probability_at_divergence_{d}']
    assert par['power']['pass_probability_at_divergence_0.002'] >= par['power']['power']


def test_tost_power_recomputes_and_arena_admits_it():
    from tools.openhex.arena import check_power
    eq = _qcfg()['equivalence']
    assert (eq['margin'], eq['alpha'], eq['variance_floor']) == (0.01, 0.05, 0.10)

    def tost(sigma, n=1024):
        se = max(sigma, eq['variance_floor']) / n ** .5
        return 2 * NormalDist().cdf(eq['margin'] / se - NormalDist().inv_cdf(.95)) - 1
    assert round(tost(.10), 4) == eq['power']['pass_probability_at_alternative'] >= eq['power']['power']
    assert round(tost(.15), 4) == eq['power']['pass_probability_at_alternative_sigma_0.15']
    power = check_power(_ecfg())
    assert power['joint'] == eq['power']['arena_check_power_joint'] >= 0.8
    assert set(power['gates']) == {'F-eq-lower', 'F-eq-upper'}


# ------------------------------------------------------------------------------------------- runner
def _log(n, flip=None):
    log = [{'color': 'red', 'action': {'type': 'rollDice'}, 'success': True, 'error': None} for _ in range(n)]
    if flip is not None:
        log[flip] = {'color': 'blue', 'action': {'type': 'endTurn'}, 'success': True, 'error': None}
    return log


def test_first_divergence_and_parity_bar():
    fd = q.first_divergence(_log(10), _log(10, flip=6))
    assert (fd['index'], fd['colors'], fd['same_action_type'], len(fd['preceding'])) == (6, ['red', 'blue'], False, 3)
    assert q.first_divergence(_log(10), _log(12))['index'] == 10
    assert q.first_divergence(None, _log(3))['index'] is None
    side = {'healthy': True, 'truncated': False, 'winner_position': 0}
    rows = [{'seed': s, 'identical': s >= 10, 'first_divergence': None if s >= 10 else fd,
             'stock': side, 'accel': side} for s in range(1024)]
    bar = {'max_divergent': 10, 'max_unhealthy': 0}
    ok = q.parity_bar(rows, {'seeds': 64, 'differing': []}, bar)
    assert ok['verdict'] == 'PASS' and ok['divergent'] == 10 and ok['first_divergence_same_type'] == 0
    rows[10] = dict(rows[10], identical=False)
    assert q.parity_bar(rows, {'seeds': 64, 'differing': []}, bar)['checks']['divergent'] is False
    rows[10] = dict(rows[10], identical=True)
    assert q.parity_bar(rows, {'seeds': 64, 'differing': [5]}, bar)['verdict'] == 'FAIL'
    rows[20] = dict(rows[20], accel=dict(side, healthy=False))
    assert q.parity_bar(rows, {'seeds': 64, 'differing': []}, bar)['checks']['unhealthy'] is False


def _arm(name, wins, seeds=200):
    """A full declared receipt of ``name`` over ``seeds`` seeds; ``wins(seed, rotation)`` -> our seat won."""
    from tools.openhex.arena import seat_assignment
    cfg = _ecfg()
    cfg['seeds'] = [cfg['seeds'][0], seeds]
    m = next(x for x in cfg['matchups'] if x['name'] == name)
    specs = [m['candidate'], *m['opponents']]
    rows = []
    for s in range(cfg['seeds'][0], cfg['seeds'][0] + seeds):
        for r in range(4):
            seats = seat_assignment(specs, r)
            won = wins(s, r)
            rows.append({'seed': s, 'rotation': r, 'seats': seats, 'candidate_position': r, 'candidate_won': won,
                         'winner_position': r if won else (r + 1) % 4, 'winner_spec': seats[r if won else (r + 1) % 4],
                         'healthy': True, 'truncated': False, 'rejected': [0] * 4, 'bridge_errors': [0] * 4,
                         'fallbacks': [0] * 4, 'defaults': [0] * 4,
                         'crash': None, 'audit_failures': 0, 'vp': [10, 5, 5, 5], 'turns': 60, 'actions': 900,
                         'plugin_diagnostics': {str(p): {'runtime': dict(IDENT if sp == ACCEL else STOCK_IDENT)}
                                                for p, sp in enumerate(seats) if sp in (ACCEL, STOCK)}})
    policies = {ACCEL: {'goodsettler_accel': dict(IDENT)}, STOCK: {'goodsettler': dict(STOCK_IDENT)}}
    return cfg, {'kind': 'openhex-arena', 'config': cfg, 'config_sha256': None, 'shard': [0, 1], 'seeds': cfg['seeds'],
                 'matchup': {'name': name, 'candidate': m['candidate'], 'opponents': m['opponents']},
                 'admission': {'policies': policies}, 'per_game': rows,
                 'source': {'commit': 'c' * 40, 'dirty': False}, 'engine_backend': 'cython',
                 'openhex': {'commit': 'o'}, 'ladder_config': cfg['ladder_config'], 'max_actions': 5000}


def _tost(tmp_path, accel_wins, stock_wins, seeds=200):
    cfg, a = _arm('gsq-accel', accel_wins, seeds)
    _, b = _arm('gsq-stock', stock_wins, seeds)
    path = tmp_path / 'eq.json'
    path.write_text(json.dumps(cfg))
    digest = sha256(path.read_bytes()).hexdigest()
    a['config_sha256'] = b['config_sha256'] = digest
    qc = _qcfg()
    qc['equivalence']['config'] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    return qc, {'accel': a, 'stock': b}


def test_tost_passes_identical_tables_and_fails_a_shifted_one(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'ROOT', Path('/'))
    base = lambda s, r: (s * 7 + r) % 7 == 0   # noqa: E731
    qc, receipts = _tost(tmp_path, base, base)
    small = q.equivalence(qc, receipts)
    # 200 seeds: se = .10 / sqrt(200) = .00707, CI half-width .0116 > .01: the floor fails identical tables
    assert small['point'] == 0 and small['sd'] == 0 and small['verdict'] == 'FAIL'
    assert small['games_with_identical_outcome'] == small['games'] == 800
    qc, receipts = _tost(tmp_path, base, base, seeds=1024)
    ok = q.equivalence(qc, receipts)
    assert ok['verdict'] == 'PASS' and ok['tost_ci'] == [-0.00514, 0.00514]
    shifted = lambda s, r: base(s, r) or (s % 10 == 0 and r == 1)   # noqa: E731
    qc, receipts = _tost(tmp_path, shifted, base, seeds=1024)
    res = q.equivalence(qc, receipts)
    assert res['point'] > 0.02 and res['verdict'] == 'FAIL' and res['checks']['upper_below_margin'] is False


def test_tost_refuses_foreign_or_drifted_receipts(tmp_path, monkeypatch):
    monkeypatch.setattr(q, 'ROOT', Path('/'))
    base = lambda s, r: s % 5 == 0   # noqa: E731
    qc, receipts = _tost(tmp_path, base, base)
    receipts['accel']['config_sha256'] = 'f' * 64
    with pytest.raises(q.Refused, match='config sha256'):
        q.equivalence(qc, receipts)
    qc, receipts = _tost(tmp_path, base, base)
    _binary(receipts['accel']['per_game'][3])
    with pytest.raises(q.Refused, match='runtime differs from the seal'):
        q.equivalence(qc, receipts)
    qc, receipts = _tost(tmp_path, base, base)
    receipts['stock']['admission'] = {'policies': {**receipts['stock']['admission']['policies'], 'x': {}}}
    with pytest.raises(q.Refused, match='different admissions'):
        q.equivalence(qc, receipts)


def _write_log(path, log):
    import gzip
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt') as fh:
        json.dump(log, fh)
    return q.trace_sha256(log)


def _qualification_run(tmp_path, base=lambda s, r: s % 7 == 0):
    """A complete, honest run directory (parity receipt + retained logs + both equivalence receipts) that PASSes."""
    qc = _qcfg()
    run = tmp_path / 'run'
    logs = run / 'parity/logs'
    first, count = qc['parity']['seeds']
    rows = []
    for seed in range(first, first + count):
        log = [{'color': 'red', 'action': {'type': 'rollDice', 'seed': seed}, 'success': True, 'error': None}]
        side = {}
        for b in ('stock', 'accel'):
            h = _write_log(logs / b / f'{seed}.json.gz', log)
            side[b] = {'seed': seed, 'rotation': 0, 'winner_position': 0, 'vp': [10, 2, 2, 2], 'turns': 70,
                       'actions': 1, 'truncated': False, 'rejected': [0] * 4, 'bridge_errors': [0] * 4,
                       'crash': None, 'healthy': True, 'seconds': 1.0, 'log_sha256': h, 'log_len': 1}
        rows.append({'seed': seed, 'identical': True, 'first_divergence': None, **side})
    replay = {'seeds': 64, 'rows': [], 'differing': []}
    for r in rows[:64]:
        log = [{'color': 'red', 'action': {'type': 'rollDice', 'seed': r['seed']}, 'success': True, 'error': None}]
        replay['rows'].append({'seed': r['seed'],
                               'log_sha256': _write_log(logs / 'accel-replay' / f'{r["seed"]}.json.gz', log)})
    parity = {'kind': 'gs-accel-parity', 'smoke': False, 'config_sha256': sha256(QCFG.read_bytes()).hexdigest(),
              'seeds': [first, count], 'identities': {'stock': dict(STOCK_IDENT), 'accel': dict(IDENT)},
              'per_game': rows, 'determinism_replay': replay,
              'result': q.parity_bar(rows, {'seeds': 64, 'differing': []}, qc['parity']['bar'])}
    digest = sha256(ECFG.read_bytes()).hexdigest()
    (run / 'equivalence').mkdir(parents=True)
    for name in ('gsq-accel', 'gsq-stock'):
        cfg, receipt = _arm(name, base, seeds=1024)
        assert cfg == _ecfg()
        receipt['config_sha256'] = digest
        (run / f'equivalence/{name}.json').write_text(json.dumps(receipt))
    return run, parity


def _save(run, parity):
    (run / 'parity/parity.json').write_text(json.dumps(parity))


def test_honest_run_passes_and_records_the_binary(tmp_path):
    run, parity = _qualification_run(tmp_path)
    _save(run, parity)
    result = q.verdict(QCFG, run)
    assert result['verdict'] == 'PASS' and result['parity']['games_paired'] == 1024
    assert result['record']['binary_sha256'] == BIN


def test_forged_parity_receipts_are_refused(tmp_path):
    """Codex HOLD on #520 @8485a64: one pair with different hashes flagged identical and zero replays, with the
    result recomputed from those rows, gave PASS. Every forgery below now refuses (rc 2)."""
    run, honest = _qualification_run(tmp_path)
    bar = _qcfg()['parity']['bar']

    def forged(edit):
        p = json.loads(json.dumps(honest))
        edit(p)
        p['result'] = q.parity_bar(p['per_game'], {'seeds': 64, 'differing': []}, bar)
        _save(run, p)
        return q.main(['verdict', str(QCFG), str(run)])

    def one_pair(p):   # the HOLD's reproduction
        p['per_game'] = p['per_game'][:1]
        p['per_game'][0]['accel']['log_sha256'] = 'f' * 64
        p['determinism_replay'] = {'seeds': 0, 'rows': [], 'differing': []}
    assert forged(one_pair) == 2

    def flagged_identical(p):   # 11 divergent games (over the bar) flagged identical, hashes kept honest
        for r in p['per_game'][:11]:
            log = [{'color': 'blue', 'action': {'type': 'endTurn'}, 'success': True, 'error': None}]
            r['accel']['log_sha256'] = _write_log(run / f'parity/logs/accel/{r["seed"]}.json.gz', log)
    assert forged(flagged_identical) == 2   # the stored result no longer recomputes (11 divergent > 10)

    run, honest = _qualification_run(tmp_path / 'b')

    def no_replay(p):
        p['determinism_replay'] = {'seeds': 0, 'rows': [], 'differing': []}
    assert forged(no_replay) == 2

    def short_replay(p):
        p['determinism_replay']['rows'] = p['determinism_replay']['rows'][:63]
    assert forged(short_replay) == 2

    def hash_without_log(p):
        p['per_game'][5]['stock']['log_sha256'] = p['per_game'][5]['accel']['log_sha256'] = 'a' * 64
    assert forged(hash_without_log) == 2

    def duplicate_seed(p):
        p['per_game'][1] = json.loads(json.dumps(p['per_game'][0]))
    assert forged(duplicate_seed) == 2

    def other_rotation(p):
        p['per_game'][3]['accel']['rotation'] = 1
    assert forged(other_rotation) == 2

    def stock_identity(p):
        p['identities']['stock'] = dict(STOCK_IDENT, torch='2.6.0')
    assert forged(stock_identity) == 2

    def unhealthy_flagged_healthy(p):
        p['per_game'][9]['accel']['rejected'] = [1, 0, 0, 0]
    assert forged(unhealthy_flagged_healthy) == 2   # health is recomputed from the raw fields
    _save(run, honest)
    assert q.main(['verdict', str(QCFG), str(run)]) == 0


def test_verdict_refuses_a_smoke_parity_receipt(tmp_path):
    (tmp_path / 'parity').mkdir()
    (tmp_path / 'parity/parity.json').write_text(json.dumps({'smoke': True}))
    assert q.main(['verdict', str(QCFG), str(tmp_path)]) == 2


# ------------------------------------------------------------------------------------------- smoke (local install)
def _local_goodsettler():
    pytest.importorskip('numpy')
    if not (ROOT / 'runs/external/good-settler/.venv').exists() or not (ROOT / 'runs/external/openhex').exists():
        pytest.skip('local GoodSettler / OpenHex install not present')


def test_smoke_accel_gs4_game_replays_identically(tmp_path):
    """One smoke seed, four accel seats, played twice: the same table log and the declared, sealed identity."""
    _local_goodsettler()
    try:
        sealed = cli.probe_goodsettler_accel(_qcfg()['runtime'], ACCEL)
    except AdmissionRefused as exc:
        pytest.skip(f'local accel build is not the declared binary: {exc}')
    seed = _qcfg()['smoke']['seeds'][0]
    first = q._play((seed, ACCEL, 5000, str(tmp_path / 'a.json.gz')))
    again = q._play((seed, ACCEL, 5000, str(tmp_path / 'b.json.gz')))
    assert first['healthy'] and first['log_sha256'] is not None
    assert first['log_sha256'] == again['log_sha256'] and first['winner_position'] == again['winner_position']
    assert first['runtimes'] == [sealed] * 4
