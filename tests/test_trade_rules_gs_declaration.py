"""The trade/expansion rules GoodSettler-table DEV declaration (experiments/trade-rules-gs-dev.json).

* four seats of Release 19's fast v3 path on t16v3: the trade-rules seats A, AB, ABC (scripts/vpto_trade_rules.py) and
  the shared control (the stock fast seat), each against three qualified accel GoodSettler seats;
* a family of three gates against one control at alpha .05/3, the +1.0 pp / LB > 0 bar per arm;
* fresh seeds disjoint from every block of this tree and from the learning loop's reservation, and a joint power of
  at least 0.8 at +2 pp, sigma .248 (arena.check_power multiplies the three gates)."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import check_seed_blocks

EXP = ROOT / 'experiments'
NAME = 'trade-rules-gs-dev.json'
ARMS = ('A', 'AB', 'ABC')


def _load(name):
    return json.loads((EXP / name).read_text())


def test_family_of_three_with_the_dev_bar_per_arm():
    cfg, ref_cfg = _load(NAME), _load('c01h-gs-dev.json')
    for key in ('kind', 'role', 'role_note', 'source', 'max_actions', 'ladder_config', 'tiles_dtype', 'tiles_accel',
                'goodsettler_accel_runtime', 'bridge'):
        assert cfg[key] == ref_cfg[key], key
    assert cfg['artifacts'] == {k: ref_cfg['artifacts'][k] for k in ('value_t16v3', 'value', 'r13')}
    assert cfg['status'] == 'ready' and cfg['amendments'] == [] and cfg['reported'] == []
    assert cfg['multiplicity'] == 3 and cfg['analysis'] == {'alpha': 0.05 / 3, 'variance_floor': 0.25}
    assert cfg['family']['siblings'] == [f'trade-rules-gs-dev:{a}' for a in ARMS]
    assert 'near_tie' not in cfg['tiles_qualification']
    assert [(g['field'], g['candidate'], g['control']) for g in cfg['gates']] == [
        (f'F-gs-{a}', f'gs-{a}', 'gs-r19') for a in ARMS]
    (ref,) = ref_cfg['gates']
    for g in cfg['gates']:
        assert (g['min_point'], g['min_lcb'], g['max_p95_ms'], g['max_rejected'], g['alternative']) == (
            ref['min_point'], ref['min_lcb'], ref['max_p95_ms'], ref['max_rejected'], ref['alternative'])
        assert g['planning_sigma'] == cfg['power']['planning_sigma'] == 0.248
    adm = cfg['admission']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict')) and 'runs/trade-rules-gs-dev-v1' in adm['launch']
    assert 'qwait-trA' in adm['launch'] and 'qwait-trA-gate' in adm['launch'] and 'vt3-gs-dev-v1/verdict.json' in adm['launch']
    for rule in ('expansion_live', 'A', 'B', 'C', 'information', 'legality', 'counters', 'smoke'):
        assert cfg['rules'][rule], rule
    assert 'PREFLIGHT' not in json.dumps(cfg) and 'RUNTIME_SMOKE' not in json.dumps(cfg)


def test_seeds_are_fresh_outside_the_loop_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (23800000, 2048) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first'] or first > plan['range_last']
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['joint_pass_probability_at_alternative'] >= 0.8
    per = {k: v['pass_probability'] for k, v in power['gates'].items()}
    assert per == {f'F-gs-{a}': cfg['power']['gates'][f'F-gs-{a}'][f'pass_probability_at_{n}'] for a in ARMS}
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 1984]))
    assert cfg['cost'].endswith('= 32,768 games.') and 4 * 4 * n == 32768
