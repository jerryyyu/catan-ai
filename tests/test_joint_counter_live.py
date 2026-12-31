
import pytest

torch = pytest.importorskip('torch')
from scripts.joint_events import PublicHistory


def test_counter_history_confirmation_and_cancellation(monkeypatch):
    monkeypatch.setattr('scripts.joint_events.engine_board', lambda _: (None, None))
    h = PublicHistory(list('abcd'), {})
    records = [dict(type='tradeProposed', player='b', tradeId=i, counterTo=0) for i in [1,2]]
    records += [dict(type='tradeCancelled', player='b', tradeId=1, reason='currentPlayerMoved'),
                dict(type='tradeExecuted', player='b', tradeId=2, partner='a')]
    assert h.update([dict(seq=i,event=e) for i,e in enumerate(records)]) == (
        dict(seat=0, action=dict(type='accept_trade')),)
    assert not h.counters
    h.consume(dict(type='tradeExecuted', player='c', tradeId=3, partner='d'))
    assert h.events[-1] == dict(seat=2, action=dict(type='settle', partner=3))


