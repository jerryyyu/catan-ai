import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scripts import joint_guarded_pick as g  # noqa: E402


@pytest.mark.parametrize(
    "values,offsets,expected",
    [
        ([1, 0, 0], [0, 0, 0], g.Selection(0, False)),
        ([1, 0, 0], [0, 1 - 1e-7, 0], g.Selection(1, True)),
        ([0, 0, 0], [0, 0, 0], g.Selection(1, True)),
        ([math.inf, math.inf, 1], [0, 1, 0], g.Selection(0, False)),
    ],
)
def test_final_gap(monkeypatch, values, offsets, expected):
    calls = []
    plans = [[], [1], [2]]

    def score(model, view, seqs, root, events, *, reuse):
        assert list(seqs) == plans and events == (3,)
        calls.append(reuse)
        return list(zip(seqs, values if reuse else [0, 1, 1], [None] * 3))

    monkeypatch.setattr(g.polished, "score", score)
    assert g.pick(None, None, iter(plans), None, iter([3]), offsets) == expected
    assert calls == ([True, False] if expected.dense else [True])


def test_misaligned(monkeypatch):
    with pytest.raises(ValueError, match="finite"):
        g.pick(None, None, [[]], None, [], [math.nan])
    monkeypatch.setattr(g.polished, "score", lambda *a, **kw: [])
    with pytest.raises(ValueError, match="complete"):
        g.pick(None, None, [[]], None, [], [0])


def test_purchase_and_dense_tie():
    torch = pytest.importorskip("torch")
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tactical import public_projection
    from catan_ai.unified_graph import GraphPolicyValue, topology
    from scripts.joint_tuned_critic import ValueOnly

    game = Game.new(list("abcd"), 1001)
    game.phase = "actions"
    game.players[0].resources = dict.fromkeys(game.players[0].resources, 2)
    view = Observation.from_game(game, 0)
    with torch.random.fork_rng():
        torch.manual_seed(172)
        net = GraphPolicyValue(topology(game.board)).eval()
        torch.nn.init.zeros_(net.value.weight)
        torch.nn.init.zeros_(net.value.bias)
        model = ValueOnly(net)
        plans = [[], [dict(type="buy_development")]]
        assert g.pick(model, view, plans, public_projection(view), [], [0, 0]) == g.Selection(0, True)
        assert g.pick(model, view, plans, public_projection(view), [], [0, 1]) == g.Selection(1, False)
