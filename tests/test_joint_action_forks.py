import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("torch")
from scripts import joint_action_forks as f, joint_stop_panel as s  # noqa: E402


def test_control_eligibility():
    world = SimpleNamespace(winner=None)
    rows = [([], 0.0, world), ([dict(type="build_city")], 1.0, world)]
    assert f.eligible(rows)
    assert not f.eligible(rows[:1])
    assert not f.eligible(rows + [([], float("inf"), world)])
    with pytest.raises(ValueError):
        f.eligible(rows + [([], float("nan"), world)])


def test_restore_on_error():
    def fail(*args):
        bot.inspected = True
        raise RuntimeError

    bot = SimpleNamespace(choose=fail, inspected=False, candidate=None, use_polish=False, audit=None)
    with pytest.raises(RuntimeError):
        f.choose_once(bot, None, 0, object())
    assert bot.candidate is None and not bot.inspected


@pytest.mark.skipif("STOP_REFERENCE" not in os.environ, reason="requires sealed #405 fixture")
@pytest.mark.parametrize("policy", ["hybrid158", "full500"])
def test_native(monkeypatch, policy):
    import random
    import torch
    from scripts.joint_rank import ServingPlanner
    from catan_ai import hybrid_serving as serving
    import json
    from scripts.joint_plan_fork import finish

    ref = Path(os.environ["STOP_REFERENCE"])
    done = json.loads(
        s.fit.checked(ref / "DONE.json", "6e81cf004d9ea3052a1ff1d66f6eaf802c4239172a94f3552ae4d45fa9c45cef")
    )
    s.c.base.select_parameter_checkpoint()
    # student() replaces value weights in place. Keep the shared Full500 cache pristine.
    field = s.fit.full.field
    monkeypatch.setattr(field, "load", field.load.__wrapped__)
    model = s.student()
    # Simulate a prior in-process student fit poisoning the shared cache.
    from functools import lru_cache

    monkeypatch.setattr(field, "load", lru_cache(maxsize=1)(field.load))
    cached = field.load("runs/u500", s.fit.full.SPEC)
    reference = field.load.__wrapped__("runs/u500", s.fit.full.SPEC)
    cached.load_state_dict(model.state_dict())
    changed = agreed = 0
    for seed in range(s.FIRST, s.FIRST + 4):
        name = f"{seed}.json"
        g = json.loads(s.fit.checked(ref / name, done["files"][name]))
        game = s.c.base.Game.new(list("abcd"), seed)
        with s.c.base.use_tiles_dtype("float32"):
            bots = f.control_planners(seed, policy)
            rngs = [random.Random(seed * 17 + i + 1) for i in range(4)]
            if policy == "hybrid158":
                control = [serving.make_hybrid(serving.PRIMARY, rng) for rng in rngs]
            else:
                control = [ServingPlanner(rng, reference, serving.PICKER.copy(), None) for rng in rngs]
                assert all(b.model is not cached and b.joint_sha256 == s.PINS["runs/u500.npz"] for b in bots)
                assert torch.equal(bots[0].model.value.weight, reference.value.weight)
                assert not torch.equal(bots[0].model.value.weight, cached.value.weight)
        assert all(s.c.base.float32_identity(b) == s.c.base.PRECISION and not b.load_error for b in bots)
        native = game.clone(copy_events=True, copy_rng=True)
        expected = finish(native, control)
        result = f.board(game, bots, model, first_turn=40)
        if policy == "hybrid158":
            assert (game.winner, game.turn) == (g["winner"], g["turns"])
        assert (game.winner, game.turn) == (expected["winner"], expected["turns"])
        assert game.events == native.events and game.rng.getstate() == native.rng.getstate()
        delta = 0
        for i, r in enumerate(result["decisions"]):
            if r is None:
                continue
            assert i == r["seat"] and r["turn"] >= 40
            if r["changed"]:
                changed += 1
            else:
                agreed += 1
                assert r["outcome"] == expected
            delta += int(r["outcome"]["winner"] == i) - int(expected["winner"] == i)
        assert result["lift"] == delta / 4
    assert changed and agreed


def test_offer_keeps_opponent_response(monkeypatch):
    import random
    from catan_ai.bots import HeuristicBot
    from catan_ai.engine import Game

    game = Game.new(list("abcd"), 21)
    planner = HeuristicBot(random.Random(1))
    while game.phase != "actions":
        i = game.current
        game.apply(i, planner.choose(f.Observation.for_policy(game, i, planner), i))
    seat = game.current
    target = (seat + 1) % 4
    game.players[seat].resources["ore"] = 1
    game.players[target].resources["grain"] = 1
    bots = [
        SimpleNamespace(model=None, net=None, setup_net=None, inspected=False, candidate=None, seat=i) for i in range(4)
    ]
    actor = f.fork_bots([bots[seat]])[0]

    def check(branch, copies):
        assert branch.current == target and branch.phase == "trade_response"
        assert copies[seat] is actor and copies[target] is not bots[target]
        assert copies[target].seat == target
        assert game.rng.getstate() == branch.rng.getstate()
        branch.apply(target, {"type": "accept_trade"})
        assert branch.current == seat and branch.turn == game.turn
        assert branch.players[seat].resources["ore"] == 0
        return True

    monkeypatch.setattr(f, "finish", check)
    assert f.continuation(
        game, bots, actor, dict(type="offer_trade", recipient=target, give={"ore": 1}, receive={"grain": 1})
    )
    assert game.players[seat].resources["ore"] == 1 and game.phase == "actions"
