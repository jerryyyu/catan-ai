from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_shadow_fit as s  # noqa: E402


def test_relative_teacher():
    row = dict(kind='policy', ids=[8], pick=8, menu=[['END_TURN']], seats=[3, 0, 1, 2],
               values=[.3, .1, .1, 0])
    game = dict(colors=list('abcd'), outcome=dict(winner='a'),
                polls=[dict(actions=[]), dict(actions=[dict(type='endTurn')], color='d', records=[row])])
    torch.testing.assert_close(s.targets(game, [1]), torch.tensor([[.6, .2, .2, 0]]))
    for labels in [[], [0], [1, 1]]:
        with pytest.raises(ValueError):
            s.targets(game, labels)
    for values in [[0]*4, [-.1, .2, .3, .4], [float('nan')]*4, [.1]*3]:
        row['values'] = values
        with pytest.raises(ValueError):
            s.targets(game, [1])
    row.update(values=[.25]*4, seats=list(range(4)))
    with pytest.raises(ValueError):
        s.targets(game, [1])


def test_roles():
    seeds = list(range(252))
    done = dict(roles=dict(train=[(s.TRAIN, i) for i in seeds],
                           dev=[('greedy-21', i+252) for i in range(1013)]))
    assert list(map(len, s.entries(done, seeds))) == [252, 1013]
    done['roles']['dev'][0] = ('greedy-21', 1)
    with pytest.raises(ValueError):
        s.entries(done, seeds)


def test_threshold_and_parent_veto():
    a = np.tile([10., 1.5, 12.], (100, 1))
    b = a.copy()
    b[:, 1] -= .002
    assert not s.compare(a, a, b)['advance']
    b[:, 1] -= .02
    assert s.compare(a, a, b)['advance']
    assert not s.compare(b - [0, .01, 0], a, b)['advance']
    b[:, 2] += .1
    assert not s.compare(a, a, b)['advance']
    b[0, 0] += 1
    with pytest.raises(ValueError):
        s.compare(a, a, b)
