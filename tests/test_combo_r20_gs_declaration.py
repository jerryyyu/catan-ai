"""The combo screen declaration at the GoodSettler table (experiments/combo-r20-gs.json).

* four opt-in Release 20 seat variants (A closer + denial + belief + stop8, B value-net discards, C both, from #635;
  D the c01 head beam with no prior, u158 never loaded, from #634) against one shared Release 20 control, each
  against three qualified accel GoodSettler seats, on one seed block;
* A, B, C: superiority gates (LCB > 0, no +1 pp point bar) in a Bonferroni family of three (alpha .05/3);
  D: a non-inferiority gate (LCB > -0.5 pp) at its own one-sided alpha .05, outside that family
  (gates_outside_family, judged by scripts/openhex_arena; tools/openhex/arena.py is pinned and unchanged);
* power 0.8 at +0.7 pp jointly over A-C (arena.check_power) and 0.8 for D at a true effect of 0 at its own alpha
  (scripts/openhex_arena.check_outside_family_power), sigma .248; fresh seeds disjoint from every declared block and from the learning loop's reservation."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks
from scripts import openhex_arena as cli

EXP = ROOT / 'experiments'
NAME = 'combo-r20-gs.json'
SUPERIORITY = {'F-gs-closer': 'gs-r20-closer', 'F-gs-dc': 'gs-r20-dc', 'F-gs-closer-dc': 'gs-r20-closer-dc'}


def _load(name):
    return json.loads((EXP / name).read_text())


def test_superiority_family_of_three_and_a_non_inferiority_arm_outside_it():
    from tools.openhex import arena
    cfg = _load(NAME)
    arena.validate_config(cfg)
    assert cfg['status'] == 'ready' and cfg['amendments'] == [] and cfg['reported'] == []
    assert cfg['multiplicity'] == 3 and cfg['analysis'] == {'alpha': .05 / 3, 'variance_floor': 0.25}
    gates = {g['field']: g for g in cfg['gates']}
    assert set(gates) == set(SUPERIORITY)
    for field, cand in SUPERIORITY.items():
        g = gates[field]
        assert (g['candidate'], g['control']) == (cand, 'gs-r20') and 'alpha' not in g
        assert (g['min_lcb'], g['min_point'], g['max_p95_ms'], g['max_rejected']) == (0.0, 0.0, 2000, 0)
        assert (g['alternative'], g['planning_sigma']) == (0.007, 0.248)
    (d,) = cli.outside_family_gates(cfg)
    assert (d['field'], d['candidate'], d['control'], d['alpha']) == ('F-gs-nou158', 'gs-r20-nou158', 'gs-r20', 0.05)
    assert (d['min_lcb'], d['min_point'], d['max_p95_ms'], d['max_rejected']) == (-0.005, None, 2000, 0)
    assert (d['alternative'], d['planning_sigma']) == (0.0, 0.248)
    assert 'OUTSIDE' in d['meaning'] and 'OUTSIDE' in cfg['multiplicity_note']
    assert "gates_outside_family['F-gs-nou158']" in cfg['gate_rule']
    adm = cfg['admission']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict'))
    assert 'runs/combo-r20-gs-v1' in adm['launch'] and 'runs/combo-r20-gs-v1' in adm['verdict']
    assert 'qwait-combo ' in adm['launch'] and 'qwait-combo-gate' in adm['launch']
    assert 'value-data-r20-500k-ultra/DONE.json' in adm['launch'] and 'onpolicy_rows' in adm['launch']
    assert 'PLACEHOLDER' not in json.dumps(cfg) and 'PENDING' not in json.dumps(cfg) and '{' not in cfg['limitations']


def test_seeds_are_fresh_outside_the_loop_and_every_arm_is_powered():
    from catan_ai.power import family_pass_probability
    from tools.openhex.arena import AdmissionRefused, check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (25000000, 16384) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    for lo, hi in ((23000000, 23500000), (23600000, 23709000), (23800000, 23809000), (24000000, 24040000)):
        assert last < lo or first > hi
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first'] or first > plan['range_last']
    power = check_power(cfg)   # the arena's joint check over the superiority family
    assert power['joint'] == cfg['power']['joint_pass_probability_at_alternative'] >= 0.8
    for field, block in cfg['power']['gates'].items():
        assert power['gates'][field]['pass_probability'] == block[f'pass_probability_at_{n}'] >= 0.8
    outside = cli.check_outside_family_power(cfg)
    block = cfg['power']['gates_outside_family']['F-gs-nou158']
    assert outside['F-gs-nou158']['pass_probability'] == block[f'pass_probability_at_{n}'] >= 0.8
    sup = {'minimum_paired_win_lift': 0.0, 'minimum_paired_lcb': 0.0}
    ni = {'minimum_paired_win_lift': -1.0, 'minimum_paired_lcb': -0.005}
    p_sup = lambda k: family_pass_probability(.007, .248, k, sup, 'paired_normal', 1, .25, 3)[0]  # noqa: E731
    p_ni = lambda k: family_pass_probability(0.0, .248, k, ni, 'paired_normal', 1, .25, 1)[0]  # noqa: E731
    need = (next(k for k in range(128, 20000) if p_sup(k) >= .8), next(k for k in range(128, 20000) if p_sup(k) ** 3 >= .8),
            next(k for k in range(128, 20000) if p_ni(k) >= .8))
    assert need == (11198, 16345, 15373) and n == -(-max(need) // 64) * 64
    assert cfg['power']['required_seeds'] == dict(zip(cfg['power']['required_seeds'], need))
    with pytest.raises(AdmissionRefused, match='underpowered'):
        check_power(dict(cfg, seeds=[first, n - 64]))
    assert cfg['cost'].endswith('= 327,680 games.') and 5 * 4 * n == 327680
