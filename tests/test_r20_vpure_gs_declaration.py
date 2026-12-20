"""The Release 20 P1-removal non-inferiority declaration at the GoodSettler table (experiments/r20-vpure-gs.json).

* one arm, Release 20's fast seat without P1 placing by #474's value-only lookahead (``r20_vpure.make_r20_vpure_seat``),
  against Release 20's fast seat, each against three qualified accel GoodSettler seats, wired as the combo screen's
  control (#636);
* one non-inferiority gate at one-sided alpha .05 (multiplicity 1): LCB > -0.5 pp, no point leg (combo arm D's margin);
* fresh seeds disjoint from every block of this tree and from the learning loop's reservation, and power 0.8 at a true
  effect of 0, sigma .248 through arena.check_power."""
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
NAME = 'r20-vpure-gs.json'
C01VM = 'checkpoints/value-c01vm'
GSA = f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'
CTRL = f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:{C01VM}'
CAND = f'{cli.VPURE_V3_MODULE}make_r20_vpure_seat:{C01VM}'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_one_arm_wired_and_pinned():
    cfg, ref = _load(NAME), _load('c01vm-gs-confirm.json')
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == {
        'gs-r20': (CTRL, [GSA] * 3), 'gs-r20-vpure': (CAND, [GSA] * 3)}
    base = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
    assert cli._swap_seat(CTRL) == (C01VM, base) == cli._swap_seat(CAND) and cli._vpure(CAND) and not cli._vpure(CTRL)
    assert cli._goodsettler_accel_seats(cfg) == [GSA] and cli._ours_policies(cfg) == []
    assert cfg['artifacts'] == {k: ref['artifacts'][k] for k in ('value_c01vm', 'value', 'r13')}
    for key in ('kind', 'role', 'role_note', 'source', 'max_actions', 'ladder_config', 'tiles_dtype', 'tiles_accel',
                'goodsettler_accel_runtime', 'bridge', 'transfer_check'):
        assert cfg[key] == ref[key], key
    assert cfg['candidate'] == CAND and cfg['control'].startswith(CTRL + ' ')
    assert 'near_tie' not in cfg['tiles_qualification']


def test_single_non_inferiority_gate():
    cfg = _load(NAME)
    assert cfg['status'] == 'ready' and cfg['amendments'] == [] and cfg['reported'] == []
    assert cfg['multiplicity'] == 1 and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (g,) = cfg['gates']
    assert (g['field'], g['candidate'], g['control']) == ('F-gs-vpure', 'gs-r20-vpure', 'gs-r20')
    assert (g['min_point'], g['min_lcb'], g['max_p95_ms'], g['max_rejected']) == (None, -0.005, 2000, 0)
    assert g['alternative'] == cfg['power']['alternative_effect'] == 0.0
    assert g['planning_sigma'] == cfg['power']['planning_sigma'] == 0.248
    adm = cfg['admission']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict'))
    assert 'runs/r20-vpure-gs-v1' in adm['launch'] and 'runs/r20-vpure-gs-v1' in adm['verdict']
    assert 'qwait-vpure' in adm['launch'] and 'qwait-vpure-gate' in adm['launch']
    assert 'QUEUE DONE combo-r20-gs' in adm['launch'] and 'QUEUE STOPPED combo-r20-gs' in adm['launch']
    assert 'TBD' not in json.dumps(cfg)


def test_seeds_are_fresh_outside_the_loop_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (26000000, 16384) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first'] or first > plan['range_last']
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] == 0.8219
    assert power['gates']['F-gs-vpure']['pass_probability'] == cfg['power']['gates']['F-gs-vpure'][f'pass_probability_at_{n}']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 15360]))
    assert cfg['cost'].endswith('= 131,072 games.') and 2 * 4 * n == 131072


def test_verdict_refuses_a_summary_hiding_per_game_rejections():
    """Codex HOLD on #637 @ad4c974 (repro): the declaration reduced to 600 synthetic seeds, shares .5 / .25, candidate
    per_game[0].rejected [1,0,0,0] and unhealthy 1 with rejected_actions left 0. arena.verdict alone reads the
    summary and PASSes; the verdict CLI's check_totals (identical to #636's) refuses it first."""
    from tools.openhex import arena
    from tests.test_openhex_arena import _dev_receipt
    cfg = dict(_load(NAME), seeds=[26000000, 600])
    seeds = range(26000000, 26000600)
    receipts = {'gs-r20-vpure': _dev_receipt(cfg, 'gs-r20-vpure', {s: .5 for s in seeds}),
                'gs-r20': _dev_receipt(cfg, 'gs-r20', {s: .25 for s in seeds})}
    for n, r in receipts.items():
        assert cli.check_totals(r, n) is r
    bad = receipts['gs-r20-vpure']
    bad['per_game'][0]['rejected'] = [1, 0, 0, 0]
    bad['unhealthy'] = 1
    bad['rejected_actions'] = 0
    assert arena.verdict(cfg, receipts)['gates']['F-gs-vpure']['pass']   # the hole the guard closes
    with pytest.raises(arena.PairingRefused, match='rejected_actions'):
        cli.check_totals(bad, 'gs-r20-vpure')
