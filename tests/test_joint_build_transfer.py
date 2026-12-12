from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_build_transfer import KINDS, SOURCES, arms, metrics  # noqa: E402


def test_same_budget_and_no_dev_or_existing_overwrites():
    labels = np.zeros((24,3),dtype=np.int32)
    labels[20:,0] = -100
    actions = np.zeros((48,16),dtype=np.int32)
    actions[40::2,1] = KINDS.index('end_turn')
    actions[41::2,1] = KINDS.index('build_city')
    data = dict(labels=labels,actions=actions,offsets=np.arange(0,49,2))
    new = [[i,1] for i in range(20,24)]
    a,b = arms(data,new,4500000)
    assert len(a)==len(b)==16 and a[:-4]==b[:-4] and sorted(b[-4:])==new
    assert (labels[20:,0]==-100).all()
    for invalid in [[[20,1],[20,1]],[[19,1]],[[20,2]],[[20,-1]]]:
        with pytest.raises(ValueError):
            arms(data,invalid,4500000)
    with pytest.raises(ValueError,match='DEV'):
        arms(data,new,4500019)


def test_require_both_controls_and_other_decision_guard():
    def panel(loss):
        return [1,True,0,[1.,False,6],[1.,True,2],[loss,True,0]]
    results = {k:{i:[panel(.9),[2,False,0,*panel(1.)[3:]]] for i in range(4)} for k in SOURCES}
    assert metrics(results)['passed']
    for game in results['greedy'].values():
        game[0][4][0]=.6
    assert not metrics(results)['passed']
    for game in results['greedy'].values():
        game[0][4][0]=1.
        game[1][5][0]=1.02
    assert not metrics(results)['passed']
