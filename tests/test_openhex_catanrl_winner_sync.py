"""A CatanRL seat whose upstream replay ends on a placeholder win while OpenHex plays on.

devcard-d2-dev-v1 crl-ctl, seed 16131581, rotation 0: red builds a settlement that cuts blue's
road, and Longest Road moves to orange off-turn. Orange then holds ten points with its two hidden
victory point cards; OpenHex checks victory only for the current player and plays on until
orange's turn. Red's upstream replay keeps every placeholder hand below a winning count, so it
moves one of orange's victory point cards to white, and white's next city wins the replay. The
fixture is red's first worker poll and its last one (every later event and sent action merged).
"""

import gzip
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex import catanrl  # noqa: E402
from tools.openhex.catanrl_worker import awaits, placeholder_winner  # noqa: E402

FIXTURE = ROOT / 'tests/fixtures/openhex/catanrl_offturn_ten_16131581.json.gz'
VP = 4


def fake_seat(winner='WHITE', public=8, cards=2, won=None, seat=1):
    colors = ['BLUE', 'RED', 'WHITE', 'ORANGE']
    players = [SimpleNamespace(victory_points=0, development_cards=[0] * 5) for _ in colors]
    if winner is not None:
        cards_held = [0] * 5
        cards_held[VP] = cards
        players[colors.index(winner)] = SimpleNamespace(victory_points=public, development_cards=cards_held)
    game = SimpleNamespace(winning_color=winner and SimpleNamespace(name=winner), vps_to_win=10,
                           player=players.__getitem__)
    return SimpleNamespace(replay=SimpleNamespace(game=game), log=SimpleNamespace(won=won), colors=colors, seat=seat)


def test_placeholder_winner_accepts_only_another_seats_hidden_card_win():
    assert placeholder_winner(fake_seat(), VP) == 'WHITE'
    assert placeholder_winner(fake_seat(winner=None), VP) is None
    assert placeholder_winner(fake_seat(won='ORANGE'), VP) is None           # OpenHex announced a win
    assert placeholder_winner(fake_seat(winner='RED'), VP) is None           # our own cards are real
    assert placeholder_winner(fake_seat(public=10, cards=0), VP) is None     # a public win
    assert placeholder_winner(fake_seat(public=8, cards=1), VP) is None      # not a win on the cards


def test_awaits_only_the_current_seat_or_its_discard():
    assert awaits({'currentPlayer': 'red'}, 'red')
    assert not awaits({'currentPlayer': 'white', 'pendingAction': None}, 'red')
    assert not awaits({'currentPlayer': 'white', 'pendingAction': {'type': 'stealFromPlayer'}}, 'red')
    discard = {'type': 'discardResources', 'players': {'red': 4}}
    assert awaits({'currentPlayer': 'white', 'pendingAction': discard}, 'red')
    assert not awaits({'currentPlayer': 'red', 'pendingAction': {**discard, 'players': {'blue': 4}}}, 'red')


@pytest.mark.skipif(not (catanrl.V2_ROOT.exists() and catanrl.LOCAL_CRITIC.is_file()),
                    reason='requires the hash-pinned CatanRL OpenHex v2 artifacts')
def test_seat_stands_aside_after_an_off_turn_ten_and_fails_closed_on_its_move():
    fixture = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    worker = catanrl.Runtime(catanrl.ROOT / 'runs/external/catanrl', 'openhex-v2-tight-batch')
    try:
        assert worker.call(fixture['first'])['actions']
        last = fixture['last']
        assert last['state']['currentPlayer'] == 'white' and not last['state'].get('pendingAction')
        result = worker.call(last)
        assert result['actions'] == [] and result['placeholder_winner'] == 'WHITE'
        assert result['replay_mismatches'] == 0
        idle = {**last, 'events': [], 'sent': []}
        assert worker.call(idle)['placeholder_winner'] == 'WHITE'
        with pytest.raises(RuntimeError, match='placeholder win for WHITE while OpenHex awaits this seat'):
            worker.call({**idle, 'state': {**last['state'], 'currentPlayer': 'red'}})
    finally:
        worker.close()
