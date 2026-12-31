import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import Game
from catan_ai.observation import Observation

pytestmark = pytest.mark.usefixtures('fitted')


@pytest.mark.parametrize('card', ['year_of_plenty', 'monopoly', 'road_building'])
def test_economic_card_is_retained_until_after_production(card):
    game = Game.new(['a', 'b', 'c', 'd'], 1461900)
    game.phase, game.turn = 'roll', 4
    game.players[0].settlements = {0}
    game.players[0].development = [(card, 0)]
    view = Observation.from_game(game, 0)
    assert any(a['type'] == 'play_development' for a in view.actions)
    action = make_policy('planner_offer_accept', 0).choose(view, 0)
    assert action == {'type': 'roll'}
    game.apply(0, action)
    assert game.players[0].development == [(card, 0)]
