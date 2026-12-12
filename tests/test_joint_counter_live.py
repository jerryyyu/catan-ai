from collections import deque
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from catan_ai.engine import RESOURCES  # noqa: E402
from scripts.joint_counter_live import pick, responses, wire  # noqa: E402
from scripts.joint_events import PublicHistory  # noqa: E402
from tools.openhex.state import Seats  # noqa: E402


def test_counter_class_and_terms_are_separate():
    mask = torch.tensor([False, False, True, True])
    base = torch.tensor([0., -1., -.2, -.4])
    terms = torch.tensor([9., 8., -3., -2.])
    assert pick(base, terms, mask) == 3
    base[0] = 2.
    assert pick(base, terms, mask) == 0
    assert pick(base[:2], terms[:2], mask[:2]) == 0


def test_counter_history_confirmation_and_cancellation():
    h = PublicHistory.__new__(PublicHistory)
    h.seats, h.events, h.cursor = Seats(list('abcd')), deque(maxlen=48), -1
    h.counters, h.accepted = set(), set()
    records = [dict(type='tradeProposed', player='b', tradeId=i, counterTo=0) for i in [1,2]]
    records += [dict(type='tradeCancelled', player='b', tradeId=1, reason='currentPlayerMoved'),
                dict(type='tradeExecuted', player='b', tradeId=2, partner='a')]
    assert h.update([dict(seq=i,event=e) for i,e in enumerate(records)]) == (
        dict(seat=0, action=dict(type='accept_trade')),)
    assert not h.counters
    h.consume(dict(type='tradeExecuted', player='c', tradeId=3, partner='d'))
    assert h.events[-1] == dict(seat=2, action=dict(type='settle', partner=3))


def test_no_duplicate_or_nested_counter():
    from dataclasses import replace
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(list('abcd'), 172)
    game.players[1].resources = dict.fromkeys(RESOURCES, 1)
    obs = replace(Observation.from_game(game, 1), phase='trade_response',
                  actions=({'type':'reject_trade'},), trade_offer={'owner':0})
    offer = dict(proposer='a', tradeId=4)
    state = dict(currentPlayer='a', trades=[])
    moves = responses(obs,state,'b',offer)
    counter = wire(moves[1],offer)
    assert counter['counterTo']==4 and moves[1]['recipient']==0
    state['trades'].append(dict(counter,proposer='b'))
    assert responses(obs,state,'b',offer)==[moves[0],*moves[2:]]
    with pytest.raises(ValueError):
        wire(moves[1],counter)
