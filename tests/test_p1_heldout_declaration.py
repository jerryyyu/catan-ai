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


def test_held_out_runs_on_the_dev_source_with_the_dev_lineup():
    """Codex HOLD @8ca7ed3: the evaluator admits a held-out only on the DEV receipt's source, candidate, control
    and lineups, with disjoint seeds and a calibration receipt. The source is pinned to the DEV snapshot."""
    umb, cfg, dev = _load('p1-heldout.json'), _load('p1-heldout-self.json'), _load('p1-self-screen.json')
    assert '75ec53099c8d798644da7329fd628eff7d168132' in umb['source'] and 'p1t10-source-v1' in umb['source']
    assert '--calibration' in umb['launch'] and '--alpha .05 --sd-floor .1' in umb['launch']
    assert '--dev-result runs/p1-self-screen-v1.json' in umb['launch']
    assert cfg['requires_dev_pass'] and cfg['inference'] == 'paired_normal' and cfg['variance_floor'] == 0.1
    assert (cfg['candidate'], cfg['control']) == (dev['candidate'], dev['control'])
    assert [p['opponents'] for p in cfg['panels']] == [p['opponents'] for p in dev['panels']]
    used = {p['seed'] + i for p in dev['panels'] for i in range(dev['seeds_per_panel'])}
    assert not used & {p['seed'] + i for p in cfg['panels'] for i in range(cfg['seeds_per_panel'])}


def test_jsettlers_is_withdrawn():
    umb = _load('p1-heldout.json')
    assert 'jsettlers' in umb['withdrawn'] and list(umb['tables']) == ['self_served']
    assert not (EXP / 'jsettlers-p1-heldout-p1.json').exists() and 'jsettlers' not in umb['gate'].lower()
