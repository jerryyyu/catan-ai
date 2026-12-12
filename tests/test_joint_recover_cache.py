import io
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_recover_cache import KINDS, extract, sample, target_index  # noqa: E402
from catan_ai.unified_graph_features import GLOBAL, VERTEX_START  # noqa: E402


def test_new_games_only():
    seeds = [s for i in range(17) for s in sample(i)]
    assert len(set(seeds))==34
    assert all(4500016<=s<4585000 and s%20!=19 for s in seeds)


def test_city_vertex_and_duplicate():
    options = np.zeros((2,16),dtype=np.uint8)
    options[:,0] = [VERTEX_START+5,VERTEX_START+2]
    options[:,1] = KINDS.index('build_city')
    action = dict(type='build_city',vertex=2)
    assert target_index(options,0,action)==1
    options[0] = options[1]
    with pytest.raises(ValueError,match='ambiguous'):
        target_index(options,0,action)


def test_cache_mapping_and_actor():
    labels = np.full((25,3),-100)
    labels[1:24:3,2] = 0
    labels[-1,1] = 0
    actions = np.zeros((2,16),dtype=np.uint8)
    actions[:,0] = [GLOBAL,VERTEX_START+4]
    actions[:,1] = [KINDS.index('end_turn'), KINDS.index('build_city')]
    buf = io.BytesIO()
    np.savez(buf,labels=labels,actions=actions,offsets=[0]*25+[2])
    g = dict(seed=4500000,winner=0,actions=[[0,dict(type='roll')]]*16+[[0,dict(type='build_city',vertex=4)]])
    assert extract(g,buf.getvalue())['draws']==[[16,0,False,1]]
    with pytest.raises(ValueError,match='actor'):
        extract(dict(g,winner=1),buf.getvalue())
    with pytest.raises(ValueError,match='TRAIN'):
        extract(dict(g,seed=4500019),buf.getvalue())
