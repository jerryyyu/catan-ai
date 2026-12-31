"""The Release 17 held-out declaration (experiments/r17-heldout.json).

* the R17 candidate is exactly the TO seat of value-heuristics-r16-dev (``value_swap_seat.make_r16_vh_to_seat``: the
  Release 16 seat with only the 'to' value-heuristic arm in front; RB and DC off) and the control is the Release 16
  release seat (``make_r15_ta_value_seat``, the base ``openhex_daemon --release r16`` serves);
* it mirrors r16-heldout (fields, lineups, precision, artifacts) with the +1.0 pp / LB > 0 bar at alpha .05;
* its seeds are disjoint from every block of this tree and its power reaches 0.8 at +2 pp."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks

EXP = ROOT / 'experiments'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_r17_mirrors_r16_heldout_with_the_plus_one_bar():
    cfg, r16 = _load('r17-heldout.json'), _load('r16-heldout.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts',
                'analysis', 'pairing', 'gate_rule', 'source', 'multiplicity'):
        assert cfg[key] == r16[key], key
    assert cfg['status'] == 'ready' and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['alternative'], gate['planning_sigma']) == (0.02, 0.29)
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]


def test_r17_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load('r17-heldout.json')
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (17900000, 2880) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('r17-heldout.json',))
    assert hits == []
    for name in ('value-heuristics-r16-dev.json', 'r16-heldout.json'):
        other = _load(name)
        a, m = other['seeds']
        assert a + 4 * m <= lo or a >= hi + 1, name
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power']['point_threshold_at_2880']
    smaller = dict(cfg, seeds=[first, 1280])   # below the 1,300 the +2 pp convention needs
    with pytest.raises(Exception, match='underpowered'):
        check_power(smaller)
