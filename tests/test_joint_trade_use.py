from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_trade_use as use  # noqa: E402


def test_only_new_purchases_count():
    before = use.resources(dict(ore=3, wheat=1, sheep=1))
    after = use.resources(dict(ore=3, wheat=2, sheep=1))
    new = use.affordable(after) - use.affordable(before)
    assert new == {'city'}
    r = use.classify(new, {'settlement'}, 'buyDevCard', 1)
    assert r['both_site'] and not r['next_new_dev'] and not r['next_new_site']
    assert use.classify(new, set(), 'buildCity', 0)['next_new_site']


def test_two_card_stratum_and_no_hands():
    a = use.classify(set(), {'city'}, 'endTurn', 1)
    b = use.classify({'road'}, {'city'}, 'buildRoad', 0)
    assert set(a) == set(use.BASE) and all(type(v) is bool for v in a.values())
    c = use.metrics([a,b])
    assert c['partner_only_site']==2 and c['two_partner_only_site']==1
    assert c['next_new_road']==1 and c['two_next_new_road']==0 and c['two_own_none']==1
    rows = [dict(seed=s, rotation=i, arm=arm, counts=c if arm=='hybrid' else use.metrics([]))
            for s in range(2) for i in range(4) for arm in ('hybrid','production')]
    assert use.flow.summarize(rows,[0,1],fields=use.METRICS)['two_own_none']['delta']==1
