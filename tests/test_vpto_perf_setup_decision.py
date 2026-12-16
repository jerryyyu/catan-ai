import pytest
from scripts.vpto_perf_setup_decision import Decisions


def test_scope_and_copy():
    cache = Decisions()
    legal = [{"edge": [0, 1]}]
    calls = []
    for rotation in range(4):
        with cache.active(rotation):
            for i in range(16):
                result = cache.decide(i, legal, lambda i=i: calls.append(i) or {"edge": [0, 1]})
                assert result == legal[0]
                result["edge"].clear()
    assert calls == list(range(16)) and not cache.entries


@pytest.mark.parametrize("change", ["order", "legal", "short"])
def test_refuse_partial_reuse(change):
    cache = Decisions()
    with cache.active(0):
        for i in range(16):
            cache.decide(i, [i], lambda i=i: i)
    with pytest.raises(ValueError, match={"order": "divergence", "legal": "illegal", "short": "incomplete"}[change]):
        with cache.active(1):
            cache.decide(int(change == "order"), [] if change == "legal" else [0], lambda: pytest.fail())
    assert not cache.entries and cache.rotation == -1


def test_rotated_observer_legality_and_hidden_deck():
    import os
    import random
    if os.environ.get("CATAN_TILES_ACCEL") != "1":
        pytest.skip("needs local integrated native exports")
    pytest.importorskip("torch")
    pytest.importorskip("tools.openhex.u158_accel")
    pytest.importorskip("tools.openhex.fast_encode")
    from pathlib import Path
    if not (Path.cwd() / "checkpoints/value-t15c.npz").exists():
        pytest.skip("needs local t15c exports")
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.vpto_perf_native_lazy import planner
    from scripts.vpto_perf_stack import observe_game
    from tools.openhex.decide_counted import CountedPolicy
    cache = Decisions()
    original = Game.new(list("abcd"), 173)
    for rotation in range(4):
        g = original.clone()
        random.Random(7 + rotation).shuffle(g.deck)
        assert g.deck != original.deck
        bots = [CountedPolicy(planner("vpto" if i == rotation else "vp", 173), lambda: []) for i in range(4)]
        with observe_game(), cache.active(rotation):
            while g.phase.startswith("setup"):
                seat = g.current
                bot = bots[seat]
                obs = Observation.for_policy(g, seat, bot)
                action = bot.choose(obs, seat)
                assert action in obs.legal_actions(seat)
                g.apply(seat, action)


@pytest.mark.parametrize("change", ["world", "model", "order", "params", "seat", "kernel"])
def test_observer_identity(change):
    from types import SimpleNamespace as NS
    from scripts.vpto_perf_setup_decision import choose

    legal = [0, 1]
    view = NS(seat=0, setup_index=0, pending_setup_vertex=None, legal_actions=lambda seat: legal)
    net = NS(meta={"npz_sha256": "a"}, dtype_name="float32", _native_mod=NS(forward_f32=abs))
    world = NS(estimated_cards=1)
    bot = NS(offline_role="vp", setup_net=net, net=net, _world=lambda obs: world)
    cache = Decisions()
    with cache.active(0):
        for _ in range(16):
            assert choose(bot, view, 0, (6,), lambda: 0) == 0
    if change == "world":
        world.estimated_cards += 1
    if change == "model":
        net.meta["npz_sha256"] = "b"
    if change == "order":
        legal.reverse()
    if change == "kernel":
        net._native_mod.forward_f32 = min
    if change == "seat":
        view.seat = 1
    with pytest.raises(ValueError, match="setup divergence"):
        with cache.active(1):
            choose(bot, view, view.seat, (7,) if change == "params" else (6,), lambda: pytest.fail())


def test_no_nesting_or_use_outside_rotation():
    cache = Decisions()
    with pytest.raises(ValueError, match="inactive"):
        cache.decide(0, [0], lambda: 0)
    with pytest.raises(ValueError, match="unexpected setup rotation"):
        with cache.active(0), Decisions().active(0):
            pytest.fail()
    assert cache.rotation == -1
