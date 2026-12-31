from copy import deepcopy
import json

import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import Game, Resource
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT, load_parameters


def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    data = {'schema': 1, 'weights': DEFAULT, 'source': source_files()}
    path.write_text(json.dumps(data))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))
    return path, data


@pytest.mark.parametrize('defect', ['nan', 'boolean', 'length', 'bounds', 'source'])
def test_invalid_or_incompatible_parameters_fail_closed(tmp_path, monkeypatch, defect):
    path, data = checkpoint(tmp_path, monkeypatch)
    data['weights'] = list(DEFAULT)
    if defect == 'nan':
        data['weights'][0] = float('nan')
    elif defect == 'boolean':
        data['weights'][2] = True
    elif defect == 'length':
        data['weights'].pop()
    elif defect == 'bounds':
        data['weights'][0] = 100
    else:
        data['source'] = {}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_parameters()


def test_nondefault_parameters_preserve_hidden_card_boundary(tmp_path, monkeypatch):
    path, data = checkpoint(tmp_path, monkeypatch)
    data['weights'] = [17., .65, .64, 1.55, .44, 1.45, 7.06, 2.8]
    path.write_text(json.dumps(data))
    game = Game.new(['a', 'b', 'c', 'd'], 1476901)
    game.phase, game.turn = 'actions', 8
    game.players[0].settlements = {0}
    game.players[0].resources.update({Resource.ORE: 3, Resource.GRAIN: 2, Resource.BRICK: 4})
    game.players[1].resources[Resource.WOOL] = 2
    game.players[1].development = [('knight', 0)]
    changed = deepcopy(game)
    changed.players[1].resources[Resource.WOOL] = 0
    changed.players[1].resources[Resource.ORE] = 2
    changed.players[1].development = [('victory_point', 0)]
    changed.deck.reverse()
    view = Observation.from_game(game, 0, include_events=False)
    other = Observation.from_game(changed, 0, include_events=False)
    assert view == other
    before = deepcopy(view)
    first, second = [make_policy('planner_parameter', 17) for _ in range(2)]
    action = first.choose(view, 0)
    assert action == second.choose(other, 0) and action in view.actions
    assert first.rng.getstate() == second.rng.getstate() and view == before


