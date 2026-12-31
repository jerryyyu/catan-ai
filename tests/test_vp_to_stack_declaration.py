"""The VP + TO stacking-check declaration (experiments/vp-to-stack.json).

* the candidate is ``value_swap_seat.make_r16_vp_to_seat`` (R16-VP + TO) and the control is R16-VP
  (``make_r16_vplace_seat``, the seat vplace-heldout-r16 confirmed and ``openhex_daemon --release r16vp`` serves);
* it mirrors vplace-heldout-r16 (fields, lineups, precision, artifacts) with the non-negative stacking bar
  (point >= +0.5 pp, LB > -0.5 pp at one-sided alpha .05);
* its seeds are disjoint from every block of this tree and the avoided ranges, and power reaches 0.8 at +1.29 pp."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks

EXP = ROOT / 'experiments'


def _load(name):
    return json.loads((EXP / name).read_text())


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
