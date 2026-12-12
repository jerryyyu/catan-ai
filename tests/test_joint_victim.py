from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_victim as v  # noqa: E402


def test_card_completes_only_new_costs():
    city = np.array([v.COSTS['city'].get(r,0) for r in v.RESOURCES])
    wool = np.array([r.value=="wool" for r in v.RESOURCES])
    assert np.array_equal(v.useful(city),wool)
    city += wool
    assert not v.useful(city).any()
    for i in np.flatnonzero(city):
        need = np.eye(5,dtype=int)[i]
        assert np.array_equal(v.useful(city-need),need)
    assert not v.useful(np.zeros(5)).any()


def test_choose_uses_relative_victim_not_menu_index():
    p = np.array([[.6,.1,.1,.1,.1],[.8,.05,.05,.05,.05],[.2]*5])
    wanted = np.array([True,False,False,False,False])
    assert v.choose([2,1],p,[2,0],wanted)==(0,1)
    assert v.choose([1,2],p,[2,0],~np.ones(5,dtype=bool))==(1,1)
    with pytest.raises(ValueError):
        v.choose([2,1],p,[2,2],wanted)


def test_gate_requires_changes_across_games_and_counts_all_opportunities():
    row = dict(n=10, useful=5, changed=3, policy=1.,belief=1.5,teacher=1.,ceiling=2.)
    assert not v.summarize(dict.fromkeys(range(19),row))['passed']
    r = v.summarize(dict.fromkeys(range(20),row))
    assert r['passed'] and r['ci95']==pytest.approx([.05,.05])
