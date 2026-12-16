"""The VP + TO stacking-check declaration (experiments/vp-to-stack.json).

* the candidate is ``value_swap_seat.make_r16_vp_to_seat`` (R16-VP + TO) and the control is R16-VP
  (``make_r16_vplace_seat``, the seat vplace-heldout-r16 confirmed and ``openhex_daemon --release r16vp`` serves);
* it mirrors vplace-heldout-r16 (fields, lineups, precision, artifacts) with the non-negative stacking bar
  (point >= +0.5 pp, LB > -0.5 pp at one-sided alpha .05);
* its seeds are disjoint from every block of this tree and the avoided ranges, and power reaches 0.8 at +1.29 pp."""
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
T15C = 'checkpoints/value-t15c'
VPTO = f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}'
VP = f'{cli.SWAP_MODULE}make_r16_vplace_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def _load(name):
    return json.loads((EXP / name).read_text())


def _matchups(cfg):
    return {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}


def test_candidate_is_vp_plus_to_and_control_is_r16_vp():
    cfg, vph = _load('vp-to-stack.json'), _load('vplace-heldout-r16.json')
    assert _matchups(cfg) == {'crl-arm': (VPTO, [CRL] * 3), 'crl-ctl': (VP, [CRL] * 3),
                              'prod-arm': (VPTO, [VP] * 3), 'prod-ctl': (VP, [VP] * 3)}
    assert _matchups(vph)['crl-arm'][0] == VP
    assert seat.FACTORY_BASES['make_r16_vp_to_seat'] == f'{seat.R16_BASE}_vh_to_vplace'
    assert seat.STACK_BASES[seat.FACTORY_BASES['make_r16_vp_to_seat']] == seat.FACTORY_BASES['make_r16_vh_to_seat']
    assert cli._swap_seat(VPTO) == (T15C, f'{seat.R16_BASE}_vh_to_vplace')
    assert cli._swap_seats(cfg) == sorted([VP, VPTO]) and cli._ours_policies(cfg) == []


def test_control_is_the_served_r16vp_seat():
    from scripts import openhex_daemon as daemon
    assert daemon.LADDER_SWAP_BASE['r16vp'] == seat.FACTORY_BASES['make_r16_vplace_seat']


def test_mirrors_vplace_heldout_with_the_stacking_bar():
    cfg, vph = _load('vp-to-stack.json'), _load('vplace-heldout-r16.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts',
                'analysis', 'pairing', 'gate_rule', 'source', 'multiplicity'):
        assert cfg[key] == vph[key], key
    assert cfg['status'] == 'ready' and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.005, -0.005, 2000, 0)
    assert (gate['alternative'], gate['planning_sigma']) == (0.0129, 0.3)
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]
    assert 'before any game' in cfg['bar_justification'] and 'Ultra' in cfg['admission']['host']
    assert 'train8' in cfg['admission']['host']


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load('vp-to-stack.json')
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18400000, 2304) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('vp-to-stack.json',))
    assert hits == []
    for a, b in ((17500000, 18323047), (18200000, 18299999), (9100000, 9199999)):
        assert hi < a or lo > b
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power']['point_threshold_at_2304']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 1600]))
