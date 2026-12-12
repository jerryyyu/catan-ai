from dataclasses import replace
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_belief_value import paired, worlds, summary  # noqa: E402


def test_shared_quantiles_and_exact_integration():
    p = np.array([[0.25, 0.75, 0, 0, 0], [0, 0.5, 0.5, 0, 0]])
    v = np.array([[0.1, 0.8, 0.9, 0.3, 0.4], [0.1, 0.1, 0.6, 0.2, 0.1]])
    np.testing.assert_allclose(paired(p, v, np.arange(64) / 64), (p * v).sum(1))
    with pytest.raises(ValueError):
        paired(p * 2, v, np.arange(64) / 64)


@pytest.mark.parametrize("phase", ["roll", "actions"])
def test_private_leaves_and_hand_swap(phase):
    g = Game.new(list("abcd"), 172)
    g.current = 2
    g.players[0].resources[RESOURCES[0]] = 2
    g.players[3].resources[RESOURCES[1]] = 1

    def view():
        return replace(
            Observation.from_game(g, 2),
            phase="steal",
            return_phase=phase,
            actions=tuple(dict(type="steal", victim=i) for i in (0, 3)),
        )

    obs = view()
    leaves = list(worlds(obs))
    assert len(leaves) == 10
    for j, v in enumerate(leaves):
        assert v.players[2].resources[RESOURCES[j % 5]] == 1
        assert v.players[2].resource_count == 1 and v.phase == phase
        target = obs.actions[j // 5]["victim"]
        assert v.players[target].resource_count == obs.players[target].resource_count - 1
        assert v.players[target].resources is None and not v.actions
    g.players[0].resources[RESOURCES[0]] = 0
    g.players[0].resources[RESOURCES[3]] = 2
    assert list(worlds(view())) == leaves
    assert not sum(obs.players[2].resources.values())
    with pytest.raises(ValueError):
        list(worlds(replace(obs, players=(replace(obs.players[0], resources={}), *obs.players[1:]))))


def test_gate_requires_both_controls():
    row = dict(
        ms=10,
        choices=dict(sampled=0, production=1, pooled=0, exact=0),
        scores=dict(sampled=0.3, production=0.2, pooled=0.3, exact=0.3),
    )
    games = {i: [row] * 3 for i in range(20)}
    assert not summary(games)["passed"]
    row["scores"]["pooled"] = 0.25
    row["choices"]["pooled"] = 1
    assert summary(games)["passed"]
