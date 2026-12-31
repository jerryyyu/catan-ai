"""Unit and regression tests for ``planner_pv2_tiles_t9_fix`` (StrategyFixValueArmT9Planner)."""
import json
from pathlib import Path

import pytest

from catan_ai.experiments import source_files
from catan_ai.parameter_planner import DEFAULT
from catan_ai.power import check_design

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def test_predeclared_dev_config_passes_power_gate():
    cfg = json.loads((ROOT / 'experiments' / 'va-t9-fix-self-screen.json').read_text())
    report = check_design(cfg)
    assert report['family_pass_probability'] >= report['power'], report


def test_predeclared_dev_seed_block_disjoint_from_all_other_manifests():
    target_path = ROOT / 'experiments' / 'va-t9-fix-self-screen.json'
    cfg = json.loads(target_path.read_text())
    lo = cfg['panels'][0]['seed']
    hi = lo + cfg['seeds_per_panel'] - 1

    def extract_intervals(obj, default_n=None):
        intervals = []
        if isinstance(obj, dict):
            n_here = obj.get('seeds_per_panel', default_n)
            seeds = obj.get('seeds')
            if isinstance(seeds, list) and len(seeds) == 2 and all(isinstance(x, int) for x in seeds):
                intervals.append((seeds[0], seeds[0] + seeds[1] - 1))
            if isinstance(obj.get('split'), dict):
                for sv in obj['split'].values():
                    if isinstance(sv, list) and len(sv) == 2 and all(isinstance(x, int) for x in sv):
                        intervals.append((sv[0], sv[0] + sv[1] - 1))
            if isinstance(obj.get('panels'), list) and isinstance(n_here, int):
                for panel in obj['panels']:
                    if isinstance(panel, dict) and isinstance(panel.get('seed'), int):
                        intervals.append((panel['seed'], panel['seed'] + n_here - 1))
            if isinstance(obj.get('fresh_seeds'), list) and isinstance(n_here, int):
                for s in obj['fresh_seeds']:
                    if isinstance(s, int):
                        intervals.append((s, s + n_here - 1))
            for k, v in obj.items():
                if k not in ('seeds', 'split', 'panels', 'fresh_seeds'):
                    intervals.extend(extract_intervals(v, n_here))
        elif isinstance(obj, list):
            for item in obj:
                intervals.extend(extract_intervals(item, default_n))
        return intervals

    for manifest in sorted((ROOT / 'experiments').glob('*.json')):
        if manifest == target_path:
            continue
        other = json.loads(manifest.read_text())
        for olo, ohi in extract_intervals(other):
            assert hi < olo or lo > ohi, (
                f'seed block {lo}..{hi} overlaps {manifest.name} ({olo}..{ohi})'
            )
