from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_grow import PARENT, PINS, compare, extension, validate  # noqa: E402


def test_inventory_floor_cannot_be_shrunk_relabelled_or_override_training():
    base = dict(inputs=['greedy-1'], dev_modulus=20, dev_residue=19,
                **{k: {'greedy-1': 'pin'} for k in PINS})
    snap = dict(base, inputs=['greedy-2', 'greedy-1'])
    extension(base, snap)
    for change in [dict(inputs=['greedy-2']), dict(dev_residue=0), dict(lr=.99),
                   *[{k: {'greedy-1': 'changed'}} for k in PINS]]:
        with pytest.raises(ValueError):
            extension(base, dict(snap, **change))


def test_parent_gate_recomputed_even_on_failed_research_fit(monkeypatch):
    monkeypatch.setattr('scripts.joint_grow.recipe', lambda name: {'inputs': ['greedy-0']})
    cfg = dict(minimum_gain=.005, max_regression=.01, minimum_relative_nll_gain=.05)
    m = dict(n=20, masked=0, uniform=2., relative_gain=.5, nll=1., value_nll=1., placement_value_nll=1.)
    baseline = {'prior/greedy': m, 'added/greedy': m}
    roles = dict(train=[['greedy-0', 1]], dev=[['greedy-0', 19], ['greedy-1', 39]])
    r = dict(config=cfg, revision=dict(head=PARENT, dirty=False), parent={}, device='mps', backend='cython',
             inputs={}, roles=roles, baseline=baseline, **compare(baseline, baseline, cfg),
             epochs=[dict(epoch=1, train_rows=10, train_s=1., metrics=baseline, sha256='pin')])
    assert not validate(r, cfg, {}, {}, roles, 'pin')['fit_passed']
    for key, value in [('passed', True), ('roles', {}), ('inputs', {'new': 1}), ('parent', {'x': 1})]:
        with pytest.raises(ValueError):
            validate(dict(r, **{key: value}), cfg, {}, {}, roles, 'pin')
    with pytest.raises(ValueError):
        validate(r, cfg, {}, {}, roles, 'changed')
    bad = deepcopy(r)
    bad['epochs'][0]['train_rows'] = 0
    with pytest.raises(ValueError):
        validate(bad, cfg, {}, {}, roles, 'pin')
