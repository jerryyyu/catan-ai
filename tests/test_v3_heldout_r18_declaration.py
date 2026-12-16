"""The encoder-v3 held-out declaration on Release 18 (experiments/v3-heldout-r18.json).

* the candidate and control are exactly the DEV pair of v3-on-vpto-dev (``make_r16_vp_to_v3_seat`` on t16v3 vs
  ``make_r16_vp_to_seat`` on t15c), and the control is the served Release 18 seat (``openhex_daemon --release r18``);
* it mirrors vplace-heldout-r16 (role, held-out semantics, gate rule) and the DEV (fields, lineups, precision, artifacts)
  with the +1.0 pp / LB > 0 bar at alpha .05, and records the DEV's sealed source and the main basis;
* its seeds are disjoint from every block of this tree and the DEV, and its power reaches 0.8 at +1.5 pp, sigma .31."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import check_seed_blocks  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402

EXP = ROOT / 'experiments'
NAME = 'v3-heldout-r18.json'
T15C, T16V3 = 'checkpoints/value-t15c', 'checkpoints/value-t16v3'
V3 = f'{cli.SWAP_MODULE}make_r16_vp_to_v3_seat:{T16V3}'
R18 = f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def _load(name):
    return json.loads((EXP / name).read_text())


def _matchups(cfg):
    return {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}


def test_seat_pair_is_the_dev_pair():
    cfg, dev = _load(NAME), _load('v3-on-vpto-dev.json')
    assert _matchups(cfg) == {'crl-arm': (V3, [CRL] * 3), 'crl-ctl': (R18, [CRL] * 3),
                              'prod-arm': (V3, [R18] * 3), 'prod-ctl': (R18, [R18] * 3)}
    assert _matchups(cfg) == _matchups(dev)
    assert cli._swap_seat(V3) == (T16V3, cli._swap_seat(R18)[1])
    assert cli._swap_seats(cfg) == sorted([V3, R18]) and cli._ours_policies(cfg) == []
    assert 'held-out confirmation' in cfg['stage'].lower() and '#484' in cfg['stage']
    assert 'separate check' in cfg['scope'] and 'Release 18' in cfg['scope']


def test_control_is_the_served_r18_seat():
    from scripts import openhex_daemon as daemon
    assert daemon.LADDER_SWAP_BASE['r18'] == seat.FACTORY_BASES['make_r16_vp_to_seat']
    assert daemon.LADDER_SWAP_BASE['r18'] == seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
    assert daemon.LADDER_VALUE_SWAP['r18'] == T15C


def test_mirrors_the_heldout_template_and_the_dev_with_the_dev_bar():
    cfg, vp, dev = _load(NAME), _load('vplace-heldout-r16.json'), _load('v3-on-vpto-dev.json')
    for key in ('kind', 'role', 'analysis', 'pairing', 'source', 'multiplicity'):
        assert cfg[key] == vp[key], key
    assert 'held-out confirmation' in cfg['role_note'] and 'vplace-heldout-r16' in cfg['role_note']
    for key in ('tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts', 'precision', 'reported'):
        assert cfg[key] == dev[key], key
    assert cfg['status'] == 'ready' and 'Codex PASS' in cfg['status_note'] and 'Ultra' in cfg['status_note']
    assert cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (gate,), (dev_gate,) = cfg['gates'], dev['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['min_point'], gate['min_lcb']) == (dev_gate['min_point'], dev_gate['min_lcb'])
    assert (gate['alternative'], gate['planning_sigma']) == (0.015, 0.31)
    assert cfg['amendments'] == [] and cfg['family']['siblings'] == ['v3-heldout-r18']
    assert '--workers 28' in cfg['admission']['launch'] and 'v3-heldout-r18' in cfg['admission']['launch']
    assert 'v3-on-vpto-dev' not in cfg['admission']['admit_only'] + cfg['admission']['verdict']


def test_records_the_sealed_dev_source():
    src, dev = _load(NAME)['dev_source'], _load('v3-on-vpto-dev.json')
    assert (src['config'], src['pr'], src['head']) == (
        'experiments/v3-on-vpto-dev.json', 484, 'ff145b28f9b3a7f55f9652fd49a63fdf6be90c0c')
    for key in ('config_sha256', 'verdict_sha256', 'summary_sha256'):
        assert len(src[key]) == 64 and int(src[key], 16) >= 0, key
    assert src['verdict_sha256'].startswith('4ffd82b0') and src['summary_sha256'].startswith('b6020127')
    assert dev['name'] == 'v3-on-vpto-dev' and dev['seeds'] == [18500000, 2240]


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18800000, 2752) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=(NAME,))
    assert hits == []
    for a, b in ((17500000, 18722535), (9100000, 9199999)):
        assert hi < a or lo > b
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power']['point_threshold_at_2752']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 2688]))
    assert cfg['cost'].endswith('= 44,032 games.') and 4 * 4 * n == 44032


def test_records_the_main_basis_and_trace_parity():
    basis = _load(NAME)['main_basis']
    assert basis['main'].startswith('c6f68f7') and 'make_r16_vp_to_v3_seat' in basis['main']
    assert 'TurnRootEncoder' in basis['active_optimizations'] and 'setup_afterstates' in basis['active_optimizations']
    assert 'Identical admission traces' in basis['parity_basis']
    assert hasattr(seat, 'make_r16_vp_to_v3_seat') and (ROOT / 'scripts' / '_tiles_accel_v3.c').exists()
