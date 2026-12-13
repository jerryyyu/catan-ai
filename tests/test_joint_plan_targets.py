# ruff: noqa: E402
from dataclasses import replace
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

torch = pytest.importorskip("torch")
from catan_ai.engine import Game
from catan_ai.observation import Observation
from catan_ai.tactical import public_projection
from catan_ai.unified_graph_features import GLOBAL
from scripts import joint_plan_targets as m


class Bot:
    _world = staticmethod(public_projection)
    net = setup_net = model = None


def fixture():
    game = Game.new(list("abcd"), 172)
    game.current = 2
    game.phase = "actions"
    game.turn = 62
    game.setup_index = 8
    game.rolled = 5
    me = game.players[2]
    me.cities = {0, 12, 28}
    me.settlements = {50, 40}
    me.development = [("victory_point", 12)]
    game.deck.remove("victory_point")
    me.resources = dict.fromkeys(me.resources, 4)
    trades = [a for a in game.legal_actions(2) if a["type"] == "bank_trade"]
    return game, trades, [{"type": "buy_development"}]


def test_marginalization_and_boundaries():
    game, trades, buy = fixture()
    v = Observation.from_game(game, 2)
    x = m.inputs(v, Bot(), buy, [trades[0]])
    assert x.kind == "between"
    assert x.wins.tolist() == pytest.approx([4 / 24, 0])
    assert not x.graph[:, GLOBAL, 11].any()
    assert not x.graph[:, GLOBAL - 3 : GLOBAL, 8:18].any()
    assert x.weights.shape == (2, 5)
    game.deck.reverse()
    game.players[0].development = [("knight", 0)]
    alt = Observation.from_game(game, 2)
    game.players[0].development = [("victory_point", 0)]
    y = m.inputs(Observation.from_game(game, 2), Bot(), buy, [trades[0]])
    z = m.inputs(alt, Bot(), buy, [trades[0]])
    for key in ("graph", "history", "weights", "wins"):
        assert torch.equal(getattr(y, key), getattr(z, key))
    assert m.inputs(v, Bot(), [], buy).kind == "stop"
    assert m.inputs(v, Bot(), [trades[0]], [trades[1]]).kind == "within"
    with pytest.raises(ValueError, match="unfiltered"):
        m.inputs(replace(v, players=(v.players[2],) * 4), Bot(), buy, [])
    with pytest.raises(ValueError, match="suffix"):
        m.inputs(v, Bot(), buy * 2, [])
    with pytest.raises(ValueError, match="nonterminal"):
        m.inputs(v, Bot(), [next(a for a in v.actions if a["type"] == "build_city")], [])


def test_forks_preserve_game(monkeypatch):
    game, trades, buy = fixture()
    bots = [Bot() for _ in range(4)]
    before = Observation.from_game(game, 2), list(game.deck), game.rng.getstate()
    calls = []

    def finish(branch, players):
        assert players[2] is not bots[2] and branch is not game
        calls.append(len(branch.deck))
        return dict(winner=2 if len(calls) == 1 else 1)

    monkeypatch.setattr(m.fork, "finish", finish)
    x, y = m.capture(game, bots, [trades[0], *buy], [])
    assert x.kind == "stop" and y.tolist() == [1, 0]
    assert calls == [23, 24]
    assert before == (Observation.from_game(game, 2), list(game.deck), game.rng.getstate())


def test_loss():
    logits = torch.tensor([[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], requires_grad=True)
    weights = torch.tensor([[0.25, 0.5, 0.0], [0.0, 0.0, 1.0]])
    wins = torch.tensor([0.25, 0.0])
    y = torch.tensor([1.0, 0.0])
    loss = m.paired_loss(logits, weights, wins, y)
    p = logits.softmax(-1)[:, 0]
    a = 0.25 + 0.25 * p[0] + 0.5 * p[1] - 1
    b = p[2]
    torch.testing.assert_close(loss, (a * a + b * b + (a - b) ** 2) / 2)
    torch.testing.assert_close(loss, m.paired_loss(logits, weights.flip(0), wins.flip(0), y.flip(0)))
    loss.backward()
    assert (logits.grad[:, 0].sign() == torch.tensor([-1, -1, 1])).all()
    assert m.paired_loss(logits, weights, wins, y * 0) > 0
    with pytest.raises(ValueError, match="mass"):
        m.paired_loss(logits, weights * 2, wins, y)


def test_native_pair_fixture():
    import os

    if os.getenv("PLAN_TARGET_FIXTURE") != "1":
        pytest.skip("requires local Cython Hybrid158 artifacts")
    from catan_ai.engine import BACKEND
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import use_tiles_dtype
    from scripts.trace_hash import float32_identity
    from scripts.joint_plan_panel import PRECISION

    assert BACKEND == "cython" and torch.get_num_threads() == 1
    select_parameter_checkpoint()
    with use_tiles_dtype("float32"):
        bots = [m.fork.NativeCritic(172 * 17 + i + 1, use_polish=False) for i in range(4)]
    assert all(float32_identity(bot) == PRECISION and not bot.load_error for bot in bots)
    game = Game.new(list("abcd"), 172)
    for _ in range(5000):
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if game.turn >= 40 and game.phase == "actions":
            options = {a["type"]: a for a in view.actions}
            if "bank_trade" in options and "buy_development" in options:
                a, b = [options["bank_trade"]], [options["buy_development"]]
                before = game.rng.getstate(), list(game.deck)
                x, y = m.capture(game, bots, a, b)
                reverse, z = m.capture(game, bots, b, a)
                assert x.kind == reverse.kind == "between" and torch.equal(y, z.flip(0))
                assert before == (game.rng.getstate(), list(game.deck)) and Observation.from_game(game, seat) == view
                print("pair", game.turn, seat, x.graph.shape, y.tolist(), PRECISION)
                return
        game.apply(seat, bots[seat].choose(view, seat))
        if game.winner is not None:
            break
    pytest.fail("missing cross-kind fixture")


def test_batched_gradient():
    from catan_ai.unified_graph import GraphPolicyValue, topology

    game, trades, buy = fixture()
    v = Observation.from_game(game, 2)
    examples = [
        (m.inputs(v, Bot(), buy, [trades[0]]), torch.tensor([1.0, 0.0])),
        (m.inputs(v, Bot(), [], [trades[1]]), torch.tensor([0.0, 0.0])),
    ]
    with torch.random.fork_rng():
        torch.manual_seed(172)
        model = GraphPolicyValue(topology(game.board), width=32)
        loss = m.batch_loss(model, examples)
        with torch.no_grad():
            individual = torch.stack([m.batch_loss(model, [e]) for e in examples]).mean()
        torch.testing.assert_close(loss, individual)
        loss.backward()
        for param in (model.project.weight, model.value.weight):
            assert param.grad.isfinite().all() and param.grad.norm() > 0
