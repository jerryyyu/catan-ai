"""The c01vm fresh-seed confirmation declaration at the GoodSettler table (experiments/c01vm-gs-confirm.json).

* one arm, Release 19's fast v3 seat on checkpoints/value-c01vm, against the same seat on t16v3, wired and pinned exactly as
  in vt3-gs-dev (#628), each against three qualified accel GoodSettler seats;
* one gate at one-sided alpha .05 (multiplicity 1): point > 0 and LCB > 0, no +1.0 pp point bar (Jerry 2026-12-19);
* fresh seeds disjoint from every block of this tree (#628's 23.70M and #629's 23.80M included) and from the learning
  loop's reservation, and power 0.8 at +0.7 pp, sigma .248 through arena.check_power."""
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
NAME = 'c01vm-gs-confirm.json'
C01VM, T16V3 = 'checkpoints/value-c01vm', 'checkpoints/value-t16v3'
GSA = f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'


def _spec(stem):
    return f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:{stem}'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_one_arm_wired_and_pinned_as_in_vt3():
    cfg, vt3 = _load(NAME), _load('vt3-gs-dev.json')
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == {
        'gs-c01vm': (_spec(C01VM), [GSA] * 3), 'gs-t16v3': (_spec(T16V3), [GSA] * 3)}
    assert [m for m in cfg['matchups']] == [m for m in vt3['matchups'] if m['name'] in ('gs-c01vm', 'gs-t16v3')]
    base = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
    assert cli._swap_seat(_spec(C01VM)) == (C01VM, base) and cli._swap_seat(_spec(T16V3)) == (T16V3, base)
    assert cli._goodsettler_accel_seats(cfg) == [GSA] and cli._ours_policies(cfg) == []
    assert cfg['artifacts'] == {k: vt3['artifacts'][k] for k in ('value_c01vm', 'value_t16v3', 'value', 'r13')}
    pin_arm, npz, meta_sha, _ = seat.PINS_V3[C01VM]
    assert pin_arm == 'c01vm' and cfg['artifacts']['value_c01vm'] == {
        'stem': C01VM, 'npz_sha256': npz, 'meta_sha256': meta_sha}
    for key in ('kind', 'role', 'role_note', 'source', 'max_actions', 'ladder_config', 'tiles_dtype', 'tiles_accel',
                'goodsettler_accel_runtime', 'bridge', 'control', 'transfer_check'):
        assert cfg[key] == vt3[key], key
    assert cfg['candidate'] == _spec(C01VM)
    assert 'near_tie' not in cfg['tiles_qualification'] and 'near_tie_rule' not in cfg['tiles_qualification']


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
