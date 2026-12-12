from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_end_panels import KINDS, menu_counts  # noqa: E402
from scripts.joint_end_audit import options  # noqa: E402


def test_pass_menu_deduplicates_vertices_and_counts_forced_moves():
    actions = ["end_turn", "build_road", "build_road", "end_turn", "end_turn", "buy_development"]
    kinds = np.asarray([KINDS.index(a) for a in actions])
    assert menu_counts(kinds, np.asarray([0, 1, 4, 6]), np.asarray([-100, 2, 1])) == Counter(
        action_phase_end_turn=2,
        available_end_turn=2,
        available_build_road=1,
        build=1,
        spend=1,
        action_phase_buy_development=1,
    )
    with pytest.raises(ValueError):
        menu_counts(kinds, np.asarray([0, 1, 4, 6]), np.asarray([-100, -100, 1]))


def test_bank_then_purchase_does_not_mutate_live_hand():
    game = Game.new(list("abcd"), 172)
    while game.phase.startswith("setup"):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase = "actions"
    seat = game.current
    game.players[seat].resources = {
        r: (4 if r.value == "lumber" else int(r.value in ("ore", "grain"))) for r in RESOURCES
    }
    view = Observation.from_game(game, seat)
    seqs = list(options(game, view))
    assert any([a["type"] for a in s] == ["bank_trade", "buy_development"] for s in seqs)
    assert not any(s[0]["type"] == "buy_development" for s in seqs)
    assert view.players[seat].resources == game.players[seat].resources
    players = list(view.players)
    players[(seat + 1) % 4] = replace(players[(seat + 1) % 4], resources={})
    with pytest.raises(ValueError, match="private"):
        list(options(game, replace(view, players=tuple(players))))
