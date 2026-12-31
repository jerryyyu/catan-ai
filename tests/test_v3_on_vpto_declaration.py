"""The t16v3-on-VP+TO screen declaration (experiments/v3-on-vpto-dev.json).

* the candidate is ``value_swap_seat.make_r16_vp_to_v3_seat`` on t16v3 and the control is R16-VP + TO on t15c
  (``make_r16_vp_to_seat``, the vp-to-stack candidate); the GoodSettler table is recorded as not declared (admission);
* it mirrors vp-to-stack (lineups, precision, t15c and u158 artifacts) with the value-swap bar (point >= +1.0 pp,
  LB > 0 at one-sided alpha .05), and pins the t16v3 export it declares;
* the base rule (if vp-to-stack fails, rebase onto R16-VP) is declared and its seats route;
* the superseded R16-base declaration is marked and never ran;
* its seeds are disjoint from every block of this tree and the avoided ranges, and power reaches 0.8 at +2.0 pp (the block stays below the latency probe's seeds)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks
from scripts import value_swap_seat as seat

EXP = ROOT / 'experiments'
T15C, T16V3 = 'checkpoints/value-t15c', 'checkpoints/value-t16v3'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_mirrors_vp_to_stack_with_the_value_swap_bar_and_pins_t16v3():
    cfg, stack = _load('v3-on-vpto-dev.json'), _load('vp-to-stack.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'analysis', 'pairing',
                'source', 'multiplicity'):
        assert cfg[key] == stack[key], key
    assert cfg['artifacts']['value'] == stack['artifacts']['value'] and cfg['artifacts']['r13'] == stack['artifacts']['r13']
    pin = seat.PINS_V3[T16V3]
    assert cfg['artifacts']['value_t16v3'] == {'stem': T16V3, 'npz_sha256': pin[1], 'meta_sha256': pin[2]}
    meta = json.loads((ROOT / f'{T16V3}.meta.json').read_text())
    assert (meta['encoder'], meta['value_arm'], meta['npz_sha256'], meta['pt_sha256']) == ('v3', 't16v3', pin[1], pin[3])
    assert cfg['status'] == 'ready'
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['alternative'], gate['planning_sigma']) == (0.02, 0.3)
    assert [(r['field'], r['candidate'], r['control']) for r in cfg['reported']] == [('F-prod', 'prod-arm', 'prod-ctl')]
    assert 'goodsettler' in cfg['gs_table'] and cfg['gs_table'].startswith('Not declared')
    assert 'ECE' in cfg['offline_evidence']['calibration'] and 'before any game' in cfg['bar_justification']


def test_r16_base_declaration_is_superseded_unrun():
    old = _load('value-swap-t16v3-r16-dev.json')
    assert old['status'] == 'superseded' and 'v3-on-vpto-dev.json' in old['superseded_by']
    assert not (ROOT / 'runs' / 'value-swap-t16v3-r16-dev-v1').exists()


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load('v3-on-vpto-dev.json')
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18500000, 2240) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('v3-on-vpto-dev.json',))
    assert hits == []
    assert hi < 18509000
    for a, b in ((17500000, 18409223), (18200000, 18299999), (9100000, 9199999)):
        assert hi < a or lo > b
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power']['point_threshold_at_2240']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 1024]))
