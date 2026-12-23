"""The Release 19 GoodSettler-table DEV declaration (experiments/r19-gs-table.json).

* the candidate is the served Release 19 seat (t16v3) and the control the served Release 18 seat (t15c), the
  v3-heldout-r18 pair, each against three qualified accel GoodSettler seats (one backend for both arms);
* the accel runtime names the binary and source of the PASS record in tools/openhex/goodsettler_accel_qualified.json;
* it mirrors gs-table-t18 (role, analysis, pairing, bar) with the +1.0 pp / LB > 0 gate at alpha .05;
* its seeds are disjoint from every block of this tree, and its power reaches 0.8 at +2 pp, sigma .236."""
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
NAME = 'r19-gs-table.json'
T15C, T16V3 = 'checkpoints/value-t15c', 'checkpoints/value-t16v3'
R19 = f'{cli.SWAP_MODULE}make_r16_vp_to_v3_seat:{T16V3}'
R18 = f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}'
GSA = f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'


def _load(name):
    return json.loads((EXP / name).read_text())


def _matchups(cfg):
    return {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}


def test_seats_are_r19_and_r18_against_accel_goodsettler():
    cfg, heldout = _load(NAME), _load('v3-heldout-r18.json')
    assert _matchups(cfg) == {'gs-r19': (R19, [GSA] * 3), 'gs-r18': (R18, [GSA] * 3)}
    held = _matchups(heldout)
    assert (held['crl-arm'][0], held['crl-ctl'][0]) == (R19, R18)
    assert cli._swap_seat(R19) == (T16V3, cli._swap_seat(R18)[1])
    assert cli._swap_seats(cfg) == sorted([R19, R18]) and cli._ours_policies(cfg) == []
    assert cli._goodsettler_accel_seats(cfg) == [GSA]
    assert not any(cli.GOODSETTLER_SEAT + ':' in o for m in cfg['matchups'] for o in m['opponents'])


def test_seats_are_the_served_releases():
    from scripts import openhex_daemon as daemon
    for release, factory, stem in (('r19', 'make_r16_vp_to_v3_seat', T16V3), ('r18', 'make_r16_vp_to_seat', T15C)):
        assert daemon.LADDER_SWAP_BASE[release] == seat.FACTORY_BASES[factory]
        assert daemon.LADDER_VALUE_SWAP[release] == stem


def test_accel_runtime_is_the_qualified_build():
    cfg = _load(NAME)
    block = cfg['goodsettler_accel_runtime']
    records = {r['binary_sha256']: r for r in json.loads(cli.GOODSETTLER_ACCEL_QUALIFIED.read_text())['qualified']}
    record = records[block['binary_sha256']]
    assert record['verdict'] == 'PASS' and record['accel_source_sha256'] == block['source_sha256']
    assert block['binary_sha256'].startswith('7602641203b7fe9c') and block['purpose'] != 'qualification'
    assert record['verdict_sha256'] in block['qualification']
    assert block['binary_sha256'] in cfg['bridge']['seat']


def test_mirrors_the_gs_table_template_with_the_dev_bar():
    cfg, t18, held = _load(NAME), _load('gs-table-t18.json'), _load('v3-heldout-r18.json')
    for key in ('kind', 'role', 'role_note', 'analysis', 'pairing', 'source', 'multiplicity', 'max_actions',
                'ladder_config'):
        assert cfg[key] == t18[key], key
    for key in ('tiles_dtype', 'tiles_accel', 'artifacts'):
        assert cfg[key] == held[key], key
    assert cfg['status'] == 'ready' and 'Codex PASS' in cfg['status_note'] and 'Ultra' in cfg['status_note']
    (gate,), (t18_gate,) = cfg['gates'], t18['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-gs', 'gs-r19', 'gs-r18')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['min_point'], gate['min_lcb'], gate['alternative']) == (
        t18_gate['min_point'], t18_gate['min_lcb'], t18_gate['alternative'])
    assert gate['planning_sigma'] == cfg['power']['planning_sigma'] == 0.236
    assert cfg['amendments'] == [] and cfg['reported'] == [] and cfg['family']['siblings'] == ['r19-gs-table']
    assert cfg['win_share_report']['upload_bar'] == 0.25 and 'never gating' in cfg['win_share_report']['rule']
    adm = cfg['admission']
    assert '--workers 28' in adm['launch'] and 'runs/r19-gs-table-v1' in adm['launch']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict'))


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (19000000, 1024) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=(NAME,))
    assert hits == []
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-gs']['point_threshold'] == cfg['power']['point_threshold_at_1024']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 896]))
    assert cfg['cost'].endswith('= 8,192 games.') and 2 * 4 * n == 8192
