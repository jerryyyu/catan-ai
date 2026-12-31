"""The GoodSettler-table screen of t18 (experiments/gs-table-t18.json).

* the declaration: arm A (R16-VP + TO with t18, gated), arm B (t17w, reported) and the control (t15c) are one seat
  factory, ``value_swap_seat.make_r16_vp_to_seat``, with three pinned stems, each against three GoodSettler seats;
  one gate (family of one), B and A - B reported; the fallback base under the #476 launch condition is declared;
* binding: t17w carries #467's pins, t18 its export pins; the committed metas name the pinned bytes;
* seeds are fresh in this tree and outside the avoided ranges; power matches the arena's check;
* routing: every arm seat is qualified and attested through value_swap_seat on the stacked base (float32);
* the swapped net drives the vplace rollouts, the trade offers and the trade answers, not only plan scoring, and the
  P1 setup net is unchanged (local weights)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks
from scripts import openhex_arena as cli

CFG = ROOT / 'experiments' / 'gs-table-t18.json'
T15C, T17W, T18 = 'checkpoints/value-t15c', 'checkpoints/value-t17w', 'checkpoints/value-t18'
GS = 'plugin:tools.openhex.goodsettler:make:uniform'


def _cfg():
    return json.loads(CFG.read_text())


# ------------------------------------------------------------------------------------------- declaration


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _cfg()
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18600000, 2048) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('gs-table-t18.json',))
    assert hits == []
    for a, b in ((17500000, 18409223), (18200000, 18299999), (18500000, 18599999), (9100000, 9199999)):
        assert hi < a or lo > b
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-gs']['point_threshold'] == cfg['power']['point_threshold_at_2048']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 900]))


# ------------------------------------------------------------------------------------------- GoodSettler admission
class _Worker:
    identity = {'source': '4242928e2deba104fbcba6a7f01c069d6bb9ec54', 'threads': 1, 'torch': '2.5.1',
                'numpy': '2.2.6', 'engine_sha256': 'e' * 64,
                'weights_sha256': '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'}


def test_goodsettler_opponents_are_admitted_by_their_pinned_worker(monkeypatch):
    """arena.admit sees the lineups without the GoodSettler opponents; the GoodSettler identity is sealed per spec."""
    from tools.openhex import goodsettler
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: _Worker())
    seen = []
    monkeypatch.setattr(cli, 'bind_tiles', lambda config: None)
    monkeypatch.setattr(cli, 'admit', lambda config: seen.append(config) or {'policies': {'x': {'artifact': 'value'}}})
    cfg = _cfg()
    record = cli.admit_with_tiles(cfg)
    assert record['policies'] == {'x': {'artifact': 'value'}, GS: {'goodsettler': _Worker.identity}}
    (rest,) = seen
    assert [(m['name'], m['candidate'], m['opponents']) for m in rest['matchups']] == \
        [(m['name'], m['candidate'], []) for m in cfg['matchups']]
    assert {k: v for k, v in rest.items() if k != 'matchups'} == {k: v for k, v in cfg.items() if k != 'matchups'}
    assert cli.admit_goodsettler({**cfg, 'role': 'smoke'}) == ({**cfg, 'role': 'smoke'}, {})


def test_goodsettler_admission_requires_the_declared_torch(monkeypatch):
    from tools.openhex import goodsettler
    from tools.openhex.arena import AdmissionRefused
    cfg = _cfg()
    assert cfg['goodsettler_runtime']['torch'] == '2.5.1'
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: type('W', (), {'identity': dict(_Worker.identity,
                                                                                            torch='2.6.0')})())
    with pytest.raises(AdmissionRefused, match='torch 2.6.0 is not the declared 2.5.1'):
        cli.admit_goodsettler(cfg)
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: type('W', (), {'identity': dict(_Worker.identity,
                                                                                            engine_sha256=None)})())
    with pytest.raises(AdmissionRefused, match='lacks'):
        cli.admit_goodsettler(cfg)
    monkeypatch.setattr(goodsettler, 'runtime', lambda pid: _Worker())
    with pytest.raises(AdmissionRefused, match='goodsettler_runtime.torch'):
        cli.admit_goodsettler({k: v for k, v in cfg.items() if k != 'goodsettler_runtime'})


def _receipt(name, cfg=None, drift=None):
    """A DEV receipt of ``name`` (4 rotations x 2 seeds) whose GoodSettler seats report the sealed runtime;
    ``drift(row, position, runtime)`` edits one arm's rows."""
    from tools.openhex.arena import seat_assignment
    cfg = cfg or _cfg()
    m = next(x for x in cfg['matchups'] if x['name'] == name)
    specs = [m['candidate'], *m['opponents']]
    rows = []
    for seed in cfg['seeds'][0], cfg['seeds'][0] + 1:
        for r in range(4):
            seats = seat_assignment(specs, r)
            diag = {str(p): {'runtime': dict(_Worker.identity), 'poll_ms': [1.0], 'upstream_ms': [1.0]}
                    for p, spec in enumerate(seats) if spec == GS}
            row = {'seed': seed, 'rotation': r, 'seats': seats, 'plugin_diagnostics': diag}
            if drift is not None:
                for p, d in list(diag.items()):
                    drift(row, p, d['runtime'])
            rows.append(row)
    return {'config': cfg, 'matchup': {'name': name, 'candidate': m['candidate'], 'opponents': m['opponents']},
            'admission': {'policies': {GS: {'goodsettler': dict(_Worker.identity)}}}, 'per_game': rows}


def _engine(row, p, rt):
    rt['engine_sha256'] = 'f' * 64


def _torch(row, p, rt):
    rt['torch'] = '2.6.0'


def _missing(row, p, rt):
    if row['rotation'] == 2:
        del row['plugin_diagnostics'][p]


DRIFTS = {'engine_sha256': _engine, 'torch': _torch, 'no runtime identity': _missing}


@pytest.mark.parametrize('kind', DRIFTS)
def test_goodsettler_runtime_drift_is_refused_in_a_receipt(kind):
    from tools.openhex.arena import PairingRefused
    cli.check_goodsettler_rows(_receipt('gs-t18'))   # the sealed runtime at every position passes
    with pytest.raises(PairingRefused, match=kind):
        cli.check_goodsettler_rows(_receipt('gs-t18', drift=DRIFTS[kind]))
    unsealed = _receipt('gs-t18')
    unsealed['admission'] = {'policies': {}}
    with pytest.raises(PairingRefused, match='no sealed GoodSettler identity'):
        cli.check_goodsettler_rows(unsealed)
    reseated = _receipt('gs-t18')
    reseated['per_game'][1]['seats'] = reseated['per_game'][0]['seats']
    with pytest.raises(PairingRefused, match='seating differs'):
        cli.check_goodsettler_rows(reseated)


def _write_receipts(path, drift=None):
    path.mkdir(parents=True, exist_ok=True)
    for name in ('gs-t18', 'gs-ctl', 'gs-t17w'):
        (path / f'{name}.json').write_text(json.dumps(_receipt(name, drift=drift if name == 'gs-t18' else None)))


@pytest.mark.parametrize('kind', DRIFTS)
def test_verdict_pair_and_merge_refuse_a_drifted_goodsettler(kind, tmp_path, monkeypatch, capsys):
    """Codex HOLD on #479: one arm's GoodSettler runtime drifted; the (stubbed PASS) verdict, pairing and merge all
    refuse (rc 2) instead of evaluating it."""
    monkeypatch.setattr(cli, 'verdict', lambda config, receipts: {'verdict': 'PASS', 'n': len(receipts)})
    monkeypatch.setattr(cli, 'pair', lambda a, b: {'paired': True})
    monkeypatch.setattr(cli, 'merge', lambda rs: dict(rs[0], **{k: 0 for k in cli.SUMMARY_KEYS}))
    clean, bad = tmp_path / 'clean', tmp_path / 'bad'
    _write_receipts(clean)
    _write_receipts(bad, DRIFTS[kind])
    assert cli.main(['--verdict', str(CFG), str(clean)]) == 0
    capsys.readouterr()
    assert cli.main(['--verdict', str(CFG), str(bad)]) == 2
    assert 'GoodSettler' in capsys.readouterr().err
    assert cli.main(['--pair', str(clean / 'gs-t18.json'), str(clean / 'gs-ctl.json')]) == 0
    assert cli.main(['--pair', str(bad / 'gs-t18.json'), str(bad / 'gs-ctl.json')]) == 2
    assert cli.main(['--merge', str(tmp_path / 'merged'), str(bad)]) == 2
    assert not (tmp_path / 'merged').exists()
