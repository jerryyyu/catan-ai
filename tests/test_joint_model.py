from copy import deepcopy




from catan_ai.engine import Game, Resource
from scripts.joint_inputs import joint_inputs
from catan_ai.observation import Observation


def test_boundary():
    game = Game.new(list('abcd'), 3)
    opponent = (game.current + 1) % 4
    other = deepcopy(game)
    for state, resource, card in [(game, Resource.ORE, 'knight'), (other, Resource.BRICK, 'victory_point')]:
        state.players[opponent].resources[resource] = 2
        state.players[opponent].development.append((card, 0))
    assert joint_inputs(Observation.from_game(game, game.current)) == joint_inputs(
        Observation.from_game(other, other.current))


