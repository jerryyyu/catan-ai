"""The c01vm fresh-seed confirmation declaration at the GoodSettler table (experiments/c01vm-gs-confirm.json).

* one arm, Release 19's fast v3 seat on checkpoints/value-c01vm, against the same seat on t16v3, wired and pinned exactly as
  in vt3-gs-dev (#628), each against three qualified accel GoodSettler seats;
* one gate at one-sided alpha .05 (multiplicity 1): point > 0 and LCB > 0, no +1.0 pp point bar (Jerry 2026-12-19);
* fresh seeds disjoint from every block of this tree (#628's 23.70M and #629's 23.80M included) and from the learning
  loop's reservation, and power 0.8 at +0.7 pp, sigma .248 through arena.check_power."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks

EXP = ROOT / 'experiments'
NAME = 'c01vm-gs-confirm.json'
C01VM, T16V3 = 'checkpoints/value-c01vm', 'checkpoints/value-t16v3'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_single_gate_positive_lift_no_point_bar():
    cfg = _load(NAME)
    assert cfg['status'] == 'ready' and cfg['amendments'] == [] and cfg['reported'] == []
    assert cfg['multiplicity'] == 1 and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (g,) = cfg['gates']
    assert (g['field'], g['candidate'], g['control']) == ('F-gs-c01vm', 'gs-c01vm', 'gs-t16v3')
    assert (g['min_point'], g['min_lcb'], g['max_p95_ms'], g['max_rejected']) == (0.0, 0.0, 2000, 0)
    assert g['alternative'] == cfg['power']['alternative_effect'] == 0.007
    assert g['planning_sigma'] == cfg['power']['planning_sigma'] == 0.248
    adm = cfg['admission']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict'))
    assert 'runs/c01vm-gs-confirm-v1' in adm['launch'] and 'runs/c01vm-gs-confirm-v1' in adm['verdict']
    assert 'qwait-c01vmC' in adm['launch'] and 'qwait-c01vmC-gate' in adm['launch']
    assert 'QUEUE DONE trade-rules-gs-dev' in adm['launch'] and 'QUEUE STOPPED trade-rules-gs-dev' in adm['launch']
    assert '-0.81' in json.dumps(cfg['dev_evidence']) and 'c01vm' in cfg['arm_choice']
    assert 'PLACEHOLDER' not in json.dumps(cfg)


def test_seeds_are_fresh_outside_the_loop_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (24000000, 7872) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    for other in ('vt3-gs-dev.json', 'trade-rules-gs-dev.json'):
        path = EXP / other
        if path.exists():
            o_first, o_n = _load(other)['seeds']
            assert last < o_first or first > o_first + 4 * o_n + 8
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first'] or first > plan['range_last']
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] == 0.8013
    assert power['gates']['F-gs-c01vm']['pass_probability'] == cfg['power']['gates']['F-gs-c01vm'][f'pass_probability_at_{n}']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 7808]))
    assert cfg['cost'].endswith('= 62,976 games.') and 2 * 4 * n == 62976
