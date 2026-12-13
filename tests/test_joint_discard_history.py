"""Drive independent native and seat-filtered OpenHex histories from a shared board."""

from dataclasses import replace
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")

from catan_ai import hybrid_serving as hs  # noqa: E402
from scripts.joint_bundled_history import bundled_history  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_events import reader  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_rank import screened_context  # noqa: E402
from tools.openhex.client import LocalTable, REFERENCE  # noqa: E402
from tools.openhex.decide import Bridge, bundle  # noqa: E402
from tools.openhex.state import reconstruct  # noqa: E402


def test_visibility_and_window():
    def drop(seat, turn):
        return dict(seat=seat, turn=turn, action=dict(type="discard", resource="ore"), resource_deltas=["private"])

    first = dict(seat=0, action=dict(type="roll"), rolled=7)
    tail = [dict(seat=0, action=dict(type="end_turn"))] * 44
    events = [first, drop(0, 2), drop(0, 2), drop(1, 2), drop(1, 3), *tail]
    merged = bundled_history(events)
    assert len(merged) == 48 and merged[0] == first
    assert merged[1:4] == tuple(dict(seat=i, action=dict(type="discard")) for i in [0, 1, 1])
    assert "resource" in events[1]["action"]
    assert bundled_history([first, *events]) == merged
    assert len(bundled_history([drop(0, 2), first, drop(0, 2)])) == 3


def replay(seed):
    table = LocalTable(seed)
    board = table.static_board()["board"]
    streams = [reader(table.client(c), "local", dice=True) for c in table.colors]
    game = Game.new(table.colors, seed)
    rng = random.Random(seed)
    bridge = Bridge()
    for i in range(100):
        # 100 shared submissions. Native discard steps are grouped into one wire action.
        seat = game.current
        color = table.colors[seat]
        assert color in table.actors(), (game.phase, table.actors(), color)
        shell, arena, ctx = reconstruct(table.view(color)["state"], color, board)
        if i == 0:
            game.board, game.robber_tile = shell.board, shell.robber_tile
        native = Observation.from_game(game, seat)
        if game.phase == "discard":
            cards = {}
            while game.phase == "discard" and seat == game.current:
                act = game.legal_actions(seat)[0]
                r = act["resource"]
                cards[r] = cards.get(r, 0) + 1
                game.apply(seat, act)
            assert table.submit(color, dict(type="discardResources", resources=bundle(cards)))["success"]
            continue
        if game.phase == "actions":
            arena = replace(arena, events=streams[seat]()[1])
            fixed = screened_context(replace(native, events=bundled_history(native.events)))
            a, b = joint_inputs(fixed), joint_inputs(arena)
            assert a == b
            assert fixed.events == arena.events
            if any(e["action"]["type"] == "discard" for e in arena.events) and len(native.actions) > 1:
                yield native, arena, fixed
            # Keep probing the same trajectory regardless of recommendations.
            action = next(a for a in native.actions if a["type"] == "end_turn")
        else:
            action = rng.choice(native.actions)
        wire = bridge._translate(action, shell, None, seat, ctx)["action"]
        assert table.submit(color, wire)["success"]
        if action["type"] == "roll":
            dice = table.view(color)["state"]["dice"]
            rolls = iter([dice["die1"], dice["die2"]])
            game.rng.randint = lambda a, b, rolls=rolls: next(rolls)
        if action["type"] == "steal":
            _, after, _ = reconstruct(table.view(color)["state"], color, board)
            (stolen,) = [
                r for r, count in after.players[seat].resources.items() if count > native.players[seat].resources[r]
            ]
            game.rng.choice = lambda cards, stolen=stolen: cards[cards.index(stolen)]
        game.apply(seat, action)


@pytest.mark.parametrize("seed,count", [(172, 12), (306, 16)])
def test_discard_parity(seed, count):
    if not (REFERENCE / "openhex/engine.py").exists() or not all(
        (hs.CHECKPOINTS / f"{stem}.npz").exists()
        for stem in ("u158", "value_tiles_va_p1", "value_tiles_va_t9", "value_tiles_va_t12s")
    ):
        pytest.skip("local reference and R13 exports required")
    bot = hs.make_hybrid(hs.PRIMARY, random.Random(seed))
    seen = 0
    differences = []
    for native, arena, fixed in replay(seed):
        seen += 1
        assert native.actions == arena.actions
        for method in ("_prior_scores", "_beam_scores"):
            score = getattr(bot, method)
            expected = score(arena, arena.actions)
            assert score(fixed, fixed.actions) == expected

        # Change only policy history. Hold planner view, resource estimates and RNG fixed.
        def pick(history, view=native):
            planner = type(bot)(random.Random(seed + view.seat), bot.model, hs.PICKER.copy(), history)
            return planner.choose(view, view.seat)

        ref = pick(lambda arena=arena: arena.events)
        assert pick(lambda fixed=fixed: fixed.events) == ref
        old = pick(None)
        if old != ref:
            differences.append((native.turn, native.seat, old, ref))
    assert seen == count

    # Characterizes the pinned release. A serving change should retire this discrepancy.
    def trade(resource):
        return dict(type="bank_trade", give="wool", receive=resource)

    assert differences == ([] if seed == 172 else [(34, 2, trade("grain"), trade("ore"))])
