
import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import Game, IllegalAction
from catan_ai.observation import Observation
from catan_ai.sim import play_game

pytestmark = pytest.mark.usefixtures('fitted')


def advance_to_actions(seed=1604000):
    game = Game.new(['a', 'b', 'c', 'd'], seed)
    bots = [make_policy('planner_offer_accept', seed * 17 + s + 1) for s in range(4)]
    while game.phase != 'actions' or game.turn < 6:
        seat = game.current
        game.apply(seat, bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat))
    return game


def test_full_game_completes_with_offer_planner_in_every_seat():
    result = play_game(['planner_offer_accept', 'tactical', 'planner_offer_accept', 'tactical'], 1604999, max_turns=600)
    assert not result.truncated and result.winner in range(4)


def test_illegal_offer_shape_is_rejected_by_the_engine():
    game = advance_to_actions()
    seat = game.current
    try:
        game.apply(seat, {'type': 'offer_trade', 'recipient': seat, 'give': {'wool': 1}, 'receive': {'ore': 1}})
    except IllegalAction:
        return
    raise AssertionError('self-offer must be illegal')
