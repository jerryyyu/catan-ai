from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts.joint_flow import FIELDS, flow, summarize  # noqa:E402


def entry(kind, color='red'):
    action = dict(type=kind)
    if kind=='proposeTrade':
        action.update(offering={'wood':1, 'ore':1}, requesting={'brick':1})
    return dict(color=color, success=True, action=action)


def test_count_only_outbound_confirmations_and_followup_once():
    trade = [entry('proposeTrade'),entry('acceptTrade','blue'),entry('confirmTrade')]
    rows = [entry('buildSettlement'),entry('proposeTrade'),entry('cancelTrade'),*trade,*trade,
            entry('buyDevCard'),entry('buildCity'),entry('buildSettlement'),entry('endTurn'),
            entry('buildCity'),entry('proposeTrade','blue'),entry('acceptTrade'),entry('confirmTrade','blue')]
    x = flow(rows, 'red')
    assert x['offers']==x['two_for_one']==3
    assert x['confirmed']==x['two_for_one_done']==x['net_cost']==2
    assert x['turns_with_trade']==x['turns_with_purchase_after']==x['turns_with_site_or_city_after']==1
    assert x['buildCity']==x['buildSettlement']==2
    assert flow([*trade,entry('endTurn'),entry('buildCity')],'red')['turns_with_purchase_after']==0


def test_unmatched_and_incomplete():
    for seq in [['confirmTrade'],['proposeTrade'],['proposeTrade','endTurn']]:
        with pytest.raises(ValueError):
            flow(list(map(entry,seq)), 'red')
    rows = [dict(seed=s,rotation=i,arm=a,counts=dict.fromkeys(FIELDS, 1 if a=='hybrid' else 0))
            for s in [0,1] for i in range(4) for a in ['production','hybrid']]
    assert summarize(rows,[0,1])['confirmed']['board_ci95']==[1,1]
    with pytest.raises(ValueError):
        summarize(rows[:-1],[0,1])
