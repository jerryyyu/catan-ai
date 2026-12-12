from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_belief as b  # noqa: E402


def test_pool_and_empty_hands():
    truth = np.array([[[1,0,0,0,0],[0,2,0,0,0],[0]*5]]*2)
    p = np.array([[[.8,.05,.05,.05,.05],[.05,.8,.05,.05,.05],[.2]*5]]*2)
    ask = np.array([-1,0])
    sizes = truth.sum(-1)
    g = b.losses(p,sizes,truth,ask)
    assert g['robber'][0] == 3 and g['offer'][0] == 2
    assert g['robber'][3] == pytest.approx(-3*np.log(.8))
    assert g['offer'][2] == pytest.approx(.7**2+(1-.7**2)**2)
    assert g['offer'][3] == pytest.approx(.2**2+(1-.95**2)**2)
    assert all(m['passed'] for m in b.summarize({'a':g,'b':g}).values())
    with pytest.raises(ValueError):
        b.losses(p,sizes+1,truth,ask)


def test_select_only_movement_and_single_card_offers():
    graph = np.zeros((5,b.GLOBAL+1,35))
    graph[0,-1,b.PHASES.index('robber')] = 1
    graph[1:4,-1,b.PHASES.index('actions')] = 1
    graph[4,-1,b.PHASES.index('trade_response')] = 1
    actions = np.zeros((5,16), dtype=int)
    actions[:,1] = b.KINDS.index('offer_trade')
    actions[:,12] = 1
    actions[2,12] = 2
    idx,ask = b.positions(dict(graph=graph, labels=np.array([[-100],[0],[0],[-100],[0]]),
                               offsets=np.arange(6), actions=actions))
    assert idx.tolist() == [0,1] and ask[idx].tolist() == [-1,1]
    graph[0,b.PLAYER_START+1,8] = 1
    with pytest.raises(ValueError,match='private'):
        b.predict(None,graph,None)
