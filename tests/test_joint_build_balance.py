from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_build_balance import KINDS, SOURCES, category, compare, counts, ratios  # noqa: E402


def test_ratio_only_on_noncity_settlement_opportunities():
    def menu(*names):
        return np.array([[0,KINDS.index(k)] for k in names])
    options=menu('build_settlement','end_turn','offer_trade')
    assert category(options,0)==1
    assert category(options,1)==category(options,2)==0
    assert category(menu('build_settlement','build_city','end_turn'),0) is None
    assert category(menu('build_settlement','build_settlement'),0) is None
    assert category(menu('build_city','end_turn'),0) is None
    with pytest.raises(ValueError):
        category(options,-1)
    w=ratios([40,60],[20,180])
    assert np.array(w)*[40,60]==pytest.approx([10,90])
    with pytest.raises(ValueError):
        ratios([0,2],[2,1])
    with pytest.raises(ValueError,match='DEV'):
        counts([('greedy-0',19)],{})


def test_both_matched_and_unweighted_required():
    def game():
        return [[i,flag,0,*[[1.,True,0] for _ in range(3)],[.9,True,0]]
                for i,flag in enumerate([False,True])]
    for arm in [3,4,5]:
        results={k:{i:game() for i in range(4)} for k in SOURCES}
        assert compare(results)['passed']
        for g in results['greedy'].values():
            g[1][arm][0]=.5
        assert not compare(results)['passed']
