from copy import deepcopy
from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_hybrid158 as h  # noqa: E402
from tools.openhex.arena import check_power  # noqa: E402


def test_frozen_planner_and_reference():
    cfg = h.config()
    assert cfg['status'] == 'diagnostic-only'
    assert cfg['picker'] == dict(width=4, depth=5, prior_weight=.05, max_penalty=.15)
    assert check_power(cfg)['joint'] >= .8
    assert cfg['fit']['checkpoint'] != cfg['reference_fit']['checkpoint']
    old = json.loads(h.greedy.SPEC.read_bytes())
    fit = json.loads(h.new.spec('greedy').read_bytes())
    for key in ('picker', 'artifacts', 'matchups', 'fit', 'qualification'):
        changed = deepcopy(cfg)
        changed[key] = [] if key == 'matchups' else {}
        with pytest.raises(ValueError):
            h.checked(changed, old, fit)


def test_same_planner_path_only_weight_swap(monkeypatch):
    monkeypatch.setattr(h.field, 'load', lambda arg: 'original')
    monkeypatch.setattr(h.new, 'load', lambda arg: 'new')
    monkeypatch.setattr(h.field, 'ranked_driver', lambda *args: args)
    args = dict(client=object(), color='blue', seed=32, arg='test')
    before = h.field.prior_driver(**args)
    after = h.driver(**args)
    assert before[3] == 'original' and after[3] == 'new'
    assert before[:3] == after[:3] and before[4] == after[4]
