
import pytest




def test_public_history_never_keeps_private_cards():
    from scripts.joint_events import PublicHistory
    from collections import deque
    from tools.openhex.state import Seats

    def stream(card):
        h = PublicHistory.__new__(PublicHistory)
        h.seats, h.events, h.cursor, h.dice = Seats(list('abcd')), deque(maxlen=48), -1, True
        events = [dict(type='devCardBought', player='a', card=card),
                  dict(type='resourcesDiscarded', player='b', resources={card: 2}),
                  dict(type='resourceStolen', player='a', target='b', resource=card),
                  dict(type='diceRolled', player='a', die1=2, die2=4)]
        result = h.update([dict(seq=i, event=e) for i, e in enumerate(events)])
        assert result[-1]['rolled'] == 6 and h.cursor == 3
        assert result[1]['action'] == {'type': 'discard'}
        with pytest.raises(ValueError, match='noncontiguous'):
            h.update([dict(seq=5, event=events[0])])
        return result
    assert stream('ore') == stream('brick')


def test_counter_history_matches_training_actor_and_ordinary_settlement(monkeypatch):
    from scripts import joint_events
    monkeypatch.setattr(joint_events, 'engine_board', lambda _: (None, None))
    h = joint_events.PublicHistory(list('abcd'), {})
    h.consume(dict(type='tradeProposed', player='c', tradeId=2, counterTo=0))
    assert not h.events
    h.consume(dict(type='tradeCancelled', player='a', tradeId=0, reason='currentPlayerMoved'))
    h.consume(dict(type='tradeExecuted', player='c', partner='a', tradeId=2))
    h.consume(dict(type='tradeProposed', player='d', tradeId=3, counterTo=1))
    h.consume(dict(type='tradeCancelled', player='d', tradeId=3, reason='cancelled'))
    h.consume(dict(type='tradeExecuted', player='a', partner='b', tradeId=4))
    assert list(h.events) == [dict(seat=0, action=dict(type='accept_trade')),
                              dict(seat=0, action=dict(type='settle', partner=1))]
    assert not h.counters and not h.accepted


@pytest.mark.parametrize('remaining', [False, True])
def test_cancel_depends_on_current_acceptors(monkeypatch, remaining):
    from scripts import joint_events
    monkeypatch.setattr(joint_events, 'engine_board', lambda _: (None, None))
    h = joint_events.PublicHistory(list('abcd'), {})
    for player in 'bcd':
        h.consume(dict(type='tradeAccepted', player=player, tradeId=2))
    h.consume(dict(type='tradeRejected', player='b', tradeId=2))
    h.consume(dict(type='tradeAnswerWithdrawn', player='c', tradeId=2))
    if not remaining:
        h.consume(dict(type='tradeAnswerWithdrawn', player='d', tradeId=2))
    h.consume(dict(type='tradeCancelled', player='a', tradeId=2, reason='cancelled'))
    assert (h.events[-1]['action']['type'] == 'settle') == remaining
    assert not h.accepted
