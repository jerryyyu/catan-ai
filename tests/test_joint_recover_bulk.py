import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.joint_recover_bulk import PARENT, PLAN, candidates, sample, sha256, validation  # noqa: E402


def test_no_explored_or_offer_targets():
    game = dict(seed=4500000,actions=[[0,dict(type=k)] for k in ['roll']*16+['end_turn','offer_trade','build_city']])
    ref = dict(seed=game['seed'],draws=[[16,0,True,None],[17,0,False,None],[18,0,False,2]])
    labels,counts = candidates(game,ref)
    assert labels==[[26,2]] and counts==dict(explore=1,offer_trade=1,build_city=1)
    for i in (0,1):
        ref['draws'][i][-1]=0
        with pytest.raises(ValueError,match='unsafe'):
            candidates(game,ref)
        ref['draws'][i][-1]=None
    with pytest.raises(ValueError,match='seed'):
        candidates(dict(game,seed=4500019),dict(ref,seed=4500019))


def test_no_failed_or_changed_parent(tmp_path):
    path = tmp_path/'check.json'
    seeds = [s for i in range(17) for s in sample(i)]
    r = dict(revision=dict(head=PARENT,dirty=False),backend='cython',plan=PLAN,passed=True,
             truncated_seeds=[],speedup=20,producer_s=20,cached_s=1,
             counts=dict(explore=1,build_city=1,build_settlement=1),
             games=[dict(seed=s) for s in seeds],outcomes=[[s,1,66] for s in seeds])
    path.write_text(json.dumps(r))
    pin = sha256(path)
    assert list(validation(path,pin))==seeds
    path.write_text(json.dumps(dict(r,passed=False)))
    for p in (pin,sha256(path)):
        with pytest.raises(ValueError):
            validation(path,p)
