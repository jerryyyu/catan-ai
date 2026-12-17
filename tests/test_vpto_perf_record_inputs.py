from dataclasses import replace

import pytest

torch = pytest.importorskip('torch')
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import topology  # noqa: E402
from scripts.joint_beam import model_scores  # noqa: E402
from scripts.joint_model import JointModel  # noqa: E402
from scripts.vpto_perf_record_inputs import _Inputs, _scores  # noqa: E402


def test_single_matches_collation_across_seats_boards_and_menus():
    encoder = _Inputs()
    model = JointModel(topology(Game.new(list('abcd'), 7).board), width=16).eval()
    for seed in (7, 31):
        game = Game.new(list('abcd'), seed)
        for _ in range(5):
            obs = Observation.from_game(game, game.current)
            root = {}
            for view in (obs, replace(obs, turn=obs.turn + 1), replace(obs, events=())):
                for moves in (view.actions, view.actions[:1]):
                    expected = model_scores(model, view, moves)
                    assert _scores(model, view, moves, encoder, root) == expected
            game.apply(game.current, obs.actions[0])
    assert not encoder.tokens
    with pytest.raises(ValueError):
        _scores(model.train(), obs, obs.actions, encoder, {})
