"""The value-placement held-out declaration on Release 16 (experiments/vplace-heldout-r16.json).

* the candidate is exactly the DEV arm of value-placement-r16-dev (``value_swap_seat.make_r16_vplace_seat``) and the
  control is the served Release 16 seat (``make_r15_ta_value_seat``, the base ``openhex_daemon --release r16`` serves);
* it mirrors r16-heldout (fields, lineups, precision, artifacts) with the DEV's +1.0 pp / LB > 0 bar at alpha .05;
* its seeds are disjoint from every block of this tree and its power reaches 0.8 at +1.5 pp, sigma .30."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks

EXP = ROOT / 'experiments'
NAME = 'vplace-heldout-r16.json'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_mirrors_r16_heldout_with_the_dev_bar():
    cfg, r16, dev = _load(NAME), _load('r16-heldout.json'), _load('value-placement-r16-dev.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts',
                'analysis', 'pairing', 'gate_rule', 'source', 'multiplicity'):
        assert cfg[key] == r16[key], key
    assert cfg['status'] == 'ready' and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (gate,), (dev_gate,) = cfg['gates'], dev['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['min_point'], gate['min_lcb']) == (dev_gate['min_point'], dev_gate['min_lcb'])
    assert (gate['alternative'], gate['planning_sigma']) == (0.015, 0.3)
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]
    assert '--workers 28' in cfg['admission']['launch'] and 'Ultra x 28' in cfg['runtime']
    assert 'encoder v3' in cfg['runtime']


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18100000, 2560) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=(NAME,))
    assert hits == []
    avoid = [(17500000, 17519479), (17600000, 17612551), (17700000, 17730727), (17800000, 17805127),
             (17900000, 17911527), (18000000, 18011271), (9100000, 9199999)]
    assert all(hi < a or lo > b for a, b in avoid)
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power']['point_threshold_at_2560']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 2496]))
    assert cfg['cost'].endswith('= 40,960 games.') and 4 * 4 * n == 40960
