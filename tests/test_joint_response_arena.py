import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_response_arena import SPEC, STEM, replies  # noqa: E402
from scripts.joint_counter_live import PRODUCTION  # noqa: E402
from tools.openhex.arena import check_power, validate_config  # noqa: E402


def test_paired_and_powered():
    cfg = json.loads(SPEC.read_bytes())
    validate_config(cfg)
    assert cfg['analysis']['alpha']==.05/8 and check_power(cfg)['joint']>=.8
    assert cfg['seeds']==[14810000,416]
    a,b = cfg['matchups']
    assert b['candidate']=='ours:'+PRODUCTION
    assert a['opponents']==b['opponents']==[b['candidate']]*3
    assert a['candidate']=='plugin:scripts.joint_response_arena:driver:'+STEM
    assert cfg['artifacts']['reply']['stem']==STEM
    assert cfg['gates'][0]['min_point']==.03


def test_verify_response_submissions():
    move = dict(reply_kind='offer_trade',menu_size=3,reply_ms=4.)
    r = dict(before='reject_trade',after='offer_trade',learned=True,counts=[1,0,2],probabilities=[.1,0,.9])
    assert list(replies([dict(response=r),move]))==[('reject_trade','offer_trade',4.)]
    for wrong in (dict(probabilities=[.1,.1,.8]),dict(learned=False),dict(before='accept_trade'),
                  dict(after='reject_trade'),dict(probabilities=[.8,0,.2])):
        with pytest.raises(ValueError):
            list(replies([dict(response=dict(r,**wrong)),move]))
    with pytest.raises(ValueError):
        list(replies([move]))
