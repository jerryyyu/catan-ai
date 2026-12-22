"""The u158 ablation declaration at the GoodSettler table (experiments/u158-ablation-gs.json): Release 21 against two
arms that each change one of u158's jobs, cost gates in a family of two, fresh seeds, and power for both at 0.6 pp."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import check_seed_blocks  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402

EXP = ROOT / 'experiments'
NAME = 'u158-ablation-gs.json'
C01VM = 'checkpoints/value-c01vm'
GSA = f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'
SPECS = {'gs-r21': f'{cli.CLOSER_V3_MODULE}make_r20_closer_dc_seat:{C01VM}',
         'gs-r21-no-nudge': f'{cli.ABLATION_MODULE}make_r21_no_nudge_seat:{C01VM}',
         'gs-r21-head-proposes': f'{cli.ABLATION_MODULE}make_r21_head_proposes_seat:{C01VM}'}


def _load(name):
    return json.loads((EXP / name).read_text())


def test_release_21_and_two_single_change_arms_are_wired():
    from tools.openhex import arena
    cfg, combo = _load(NAME), _load('combo-r20-gs.json')
    arena.validate_config(cfg)
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == {
        n: (s, [GSA] * 3) for n, s in SPECS.items()}
    assert SPECS['gs-r21'] == next(m['candidate'] for m in combo['matchups'] if m['name'] == 'gs-r20-closer-dc')
    assert cli._closer_arm(SPECS['gs-r21']) == 'C'
    assert cli._ablation(SPECS['gs-r21-no-nudge']) == {'beam': 'u158', 'prior': 'none'}
    assert cli._ablation(SPECS['gs-r21-head-proposes']) == {'beam': 'head', 'prior': 'u158'}
    assert cli._goodsettler_accel_seats(cfg) == [GSA] and cli._ours_policies(cfg) == []
    for key in ('kind', 'role', 'source', 'artifacts', 'max_actions', 'ladder_config', 'tiles_dtype', 'tiles_accel',
                'goodsettler_accel_runtime', 'bridge', 'transfer_check'):
        assert cfg[key] == combo[key], key
    assert 'near_tie' not in cfg['tiles_qualification'] and cfg['status'] == 'ready' and cfg['amendments'] == []


def test_cost_gates_and_the_predeclared_reading():
    cfg = _load(NAME)
    assert cfg['multiplicity'] == 2 and cfg['analysis'] == {'alpha': .05 / 2, 'variance_floor': 0.25}
    assert {(g['field'], g['candidate'], g['control']) for g in cfg['gates']} == {
        ('F-gs-nudge-cost', 'gs-r21', 'gs-r21-no-nudge'), ('F-gs-proposer-cost', 'gs-r21', 'gs-r21-head-proposes')}
    for g in cfg['gates']:
        assert (g['min_lcb'], g['min_point'], g['alternative'], g['planning_sigma']) == (0.0, 0.0, 0.006, 0.248)
        assert (g['max_p95_ms'], g['max_rejected']) == (2000, 0) and "not a promotion gate" in g['meaning']
    pairs = [(r['candidate'], r['control']) for r in cfg['reported']]
    assert {(c, k) for k, c in ((g['candidate'], g['control']) for g in cfg['gates'])} <= set(pairs)   # upper bounds
    assert ('gs-r21-no-nudge', 'gs-r21-head-proposes') in pairs and ('gs-r21-head-proposes', 'gs-r21-no-nudge') in pairs
    keys = [f'{r["field"]}:{r["candidate"]}' for r in cfg['reported']]
    assert len(set(keys)) == len(keys)   # arena.verdict keys them so
    assert set(cfg['reading']['per_change']) == {'COSTS', 'CHEAP', 'UNRESOLVED', 'note'}
    assert len(cfg['reading']['outcomes']) == 5
    adm = cfg['admission']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict'))
    assert 'QUEUE DONE c02v-gs-confirm' in adm['launch'] and '__' not in json.dumps(cfg)


def test_seeds_are_fresh_and_both_gates_are_powered():
    from tools.openhex.arena import AdmissionRefused, check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (28000000, 17792) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    assert last < json.loads((EXP / 'loop' / 'seed-plan.json').read_text())['range_first']
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['joint_pass_probability_at_alternative'] >= 0.8
    for field, block in cfg['power']['gates'].items():
        assert power['gates'][field] == {'pass_probability': block[f'pass_probability_at_{n}'],
                                         'point_threshold': block[f'point_threshold_at_{n}']}
    with pytest.raises(AdmissionRefused, match='underpowered'):
        check_power(dict(cfg, seeds=[first, n - 64]))
    assert cfg['cost'].endswith('= 213,504 games.') and 3 * 4 * n == 213504
