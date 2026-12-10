"""The P1 held-out declaration (experiments/p1-heldout.json) is internally consistent and uses fresh seeds."""
import json
from pathlib import Path

from catan_ai.power import check_design

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'experiments'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_self_table_is_fresh_admissible_and_powered():
    cfg, dev = _load('p1-heldout-self.json'), _load('p1-self-screen.json')
    assert (cfg['candidate'], cfg['control']) == (dev['candidate'], dev['control'])
    assert cfg['panels'][0]['opponents'] == dev['panels'][0]['opponents']
    first, n = cfg['panels'][0]['seed'], cfg['seeds_per_panel']
    dev_first = dev['panels'][0]['seed']
    assert first + n <= dev_first or first >= dev_first + dev['seeds_per_panel']
    t11 = _load('value-data-t11.json') if (EXP / 'value-data-t11.json').exists() else None
    if t11:
        assert first >= t11['seeds'][0] + t11['seeds'][1] or first + n <= t11['seeds'][0]
    assert cfg['variance_floor'] == 0.1 and n >= 512 and cfg['gates']['minimum_paired_lcb'] == 0.0
    design = check_design(cfg)
    assert design['family_pass_probability'] >= 0.8


def test_jsettlers_tables_share_one_design():
    t9, p1 = _load('jsettlers-p1-heldout-t9.json'), _load('jsettlers-p1-heldout-p1.json')
    dev = _load('jsettlers-p1-dev-p1.json')
    assert (t9['policy'], p1['policy']) == ('planner_pv2_tiles_va_t9', 'planner_pv2_tiles_va_p1')
    for key in ('seed', 'games', 'shards', 'jsettlers', 'timeout_sec_per_game', 'pass_bar'):
        assert t9[key] == p1[key], key
    assert p1['seed'] != dev['seed'] and p1['games'] == 2048 and p1['shards'] == 4
    ports = [c['server']['port'] + 100 * k for c in (t9, p1) for k in range(c['shards'])]
    assert len(set(ports)) == len(ports)
    used = {json.loads(f.read_text()).get('seed') for f in EXP.glob('jsettlers-*.json') if 'p1-heldout' not in f.name}
    assert p1['seed'] not in used
