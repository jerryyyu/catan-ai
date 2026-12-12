from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_replies as jr  # noqa: E402


def test_reply_mask_and_reversed_menu():
    def action(kind):
        return [0, kind, 0, 0, 0, jr.HEADS.index('response')]
    a, r = action(jr.ACCEPT), action(jr.REJECT)
    data = dict(actions=np.array([r, a, r, r, a]), labels=np.array([[-100], [1], [1]]),
                offsets=np.array([0, 1, 3, 5]))
    ix, truth = jr.replies(data)
    assert ix.tolist() == [1, 2]
    assert truth.tolist() == [False, True]
    data['actions'][1] = r
    with pytest.raises(ValueError, match='invalid reply'):
        jr.replies(data)


def test_shape_prior_and_fallback(monkeypatch):
    train = [(1, '1:1', False, None), (1, '2:1', True, None)]
    dev = [(2, '1:1', True, None), (2, '2:1', False, None), (2, '1:2', True, None)]
    monkeypatch.setattr(jr, 'reply_rows', lambda entries, _: iter(train if entries[0][1] == 1 else dev))
    monkeypatch.setattr(jr, 'predict', lambda *_: [(1., True), (0., False), (1., True)])
    args = (None, jr.training_prior([('g', 1)], None), [('g', 2)], None, dict(seed=172, bootstrap_samples=100, min_balanced_accuracy=.55))
    result = jr.evaluate(*args, 3)
    assert result['summary']['prior_brier'] == .25
    assert result['summary']['shape_brier'] == .75
    assert result['summary']['improvement_ci95'] == [.75, .75]
    assert result['summary']['passed']
    with pytest.raises(ValueError, match='differs'):
        jr.evaluate(*args, 4)


def test_accuracy_alone_cannot_pass():
    rows = [Counter(n=100, yes=99, tp=99, tn=0, base=5, loss=1)]
    summary = jr.summarize(rows, dict(seed=172, bootstrap_samples=100, min_balanced_accuracy=.55))
    assert summary['balanced_accuracy'] == .5
    assert not summary['passed']
