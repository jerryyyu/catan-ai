from pathlib import Path
import random
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_opportunity import KINDS, measure, summarize, swap  # noqa: E402


def data():
    # Two forced rows, an affordable city declined, one masked, one taken.
    a = np.zeros((8,16),dtype=np.int32)
    a[[2,4,6],1] = KINDS.index('build_city')
    labels = np.full((5,3),-100)
    labels[:,0] = [0,0,1,-100,0]
    return dict(actions=a,offsets=np.array([0,1,2,4,6,8]),labels=labels)


def test_preserve_uniform_and_choices_with_declined_city():
    d = data()
    new = swap(d,[0,1,4],[0],random.Random(0))
    assert new==[0,2,4]
    assert measure(d,new)['build_city']==dict(available=2,taken=1,masked=0)
    assert measure(d,range(5))['build_city']['masked']==1
    d['labels'][1,2] = 0
    assert swap(d,[0,1,4],[0],random.Random(0))==[0,1,4]


def test_preserve_specialists_and_refuse_bad_labels():
    d = data()
    d['actions'][0,5] = 3
    assert swap(d,[0],[],random.Random(1))==[0]
    d['labels'][1,0] = 1
    with pytest.raises(ValueError, match='menu'):
        swap(d,[1],[],random.Random(1))


def test_paired_game_resampling():
    rows = [{k:dict(opportunities=n*v) for k,v in [('all',4),('base',2),('swap',3)]} for n in range(1,6)]
    assert summarize(rows)['gain_ci95']==[.5,.5]
