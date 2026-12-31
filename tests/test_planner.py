from copy import deepcopy

import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import Game, Resource
from catan_ai.observation import Observation

pytestmark = pytest.mark.usefixtures('fitted')


def test_planner_executes_a_winning_trade_then_city():
    game = Game.new(['a', 'b', 'c', 'd'], 1419001)
    game.phase, game.turn = 'actions', 8
    p = game.players[0]
    p.cities, p.settlements = {0, 2, 4}, {6, 8, 10}
    p.resources[Resource.ORE], p.resources[Resource.GRAIN] = 3, 1
    p.resources[Resource.BRICK] = 4
    bot = make_policy('planner_offer_accept', 1)
    for _ in range(3):
        if game.winner is not None:
            break
        view = Observation.from_game(game, 0)
        action = bot.choose(view, 0)
        assert action in view.actions
        game.apply(0, action)
    assert game.winner == 0


@pytest.mark.parametrize('policy', ['planner_offer_accept'])
def test_planner_preserves_observation_and_ignores_unobserved_cards(policy):
    game = Game.new(['a', 'b', 'c', 'd'], 1419001)
    game.phase, game.turn = 'actions', 8
    game.players[0].settlements = {0}
    game.players[0].resources[Resource.ORE] = 3
    game.players[0].resources[Resource.GRAIN] = 2
    altered = deepcopy(game)
    altered.deck.reverse()
    altered.players[1].development = [('knight', 0)]
    game.players[1].development = [('victory_point', 0)]
    view = Observation.from_game(game, 0)
    before = deepcopy(view)
    changed = Observation.from_game(altered, 0)
    assert view == changed
    action = make_policy(policy, 1).choose(view, 0)
    assert action == make_policy(policy, 1).choose(changed, 0)
    assert view == before


def test_production_robber_counts_cities_and_penalizes_own_income():
    game = Game.new(['a', 'b', 'c', 'd'], 1419001)
    tile_index = next(i for i, tile in enumerate(game.board.tiles) if tile.number == 6)
    vertex = game.board.tiles[tile_index].vertices[0]
    game.players[0].settlements = {vertex}
    bot = make_policy('planner_offer_accept', 1)
    own = bot._robber_score(Observation.from_game(game, 0), 0, tile_index)
    assert own == -10
    game.players[0].settlements.clear()
    game.players[1].settlements = {vertex}
    settlement = bot._robber_score(Observation.from_game(game, 0), 0, tile_index)
    game.players[1].settlements.clear()
    game.players[1].cities = {vertex}
    city = bot._robber_score(Observation.from_game(game, 0), 0, tile_index)
    assert city > 2 * settlement > 0
