from dataclasses import replace
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip("torch")
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.purchase_scoring import deck_prior  # noqa: E402
from scripts.joint_native_critic import NativeCritic, critic  # noqa: E402
from scripts.joint_native_screen import ZeroValue  # noqa: E402
from scripts.joint_public_deck import paired_scores, scoring_view  # noqa: E402
from tools.openhex.state import Seats, synthetic_events  # noqa: E402


def fixture():
    order = list("abcd")
    game = Game.new(order, 172)
    game.phase = "actions"
    game.turn = 60
    game.current = 1
    game.rolled = 6
    game.setup_index = 8
    game.players[1].resources = {r: 1 for r in RESOURCES}
    game.players[1].development = [("victory_point", 4)]
    game.players[2].knights = 1
    game.players[3].development = [("knight", 4)]
    players = [dict(color=c, devCardCount=int(c == "d"), handSize=0, playedDevCards={}) for c in order]
    players[1].update(
        hand={k: 1 for k in ("wood", "brick", "sheep", "wheat", "ore")},
        devCards={"victoryPoint": 1},
        playedDevCards={"roadBuilding": 1},
    )
    players[2].update(playedDevCards={"knight": 1, "monopoly": 2, "yearOfPlenty": 1}, knightsPlayed=1)
    state = dict(players=players, turnOrder=order, turnNumber=61, devCardDeck={"remaining": 18}, currentPlayer="b")
    events = synthetic_events(dict(state, _me="b"), Seats(order), 60)
    plays = tuple(
        dict(seat=s, action=dict(type="play_development", card=c))
        for s, c in [(2, "monopoly"), (1, "road_building"), (2, "knight"), (2, "year_of_plenty"), (2, "monopoly")]
    )
    history = plays + tuple(dict(seat=i % 4, action=dict(type="end_turn")) for i in range(52))
    native = replace(Observation.from_game(game, 1), events=tuple(dict(e, counts=[0, 5, 0, 0]) for e in history))
    return state, replace(native, setup_index=0, events=events), native


def test_public_plays_outlive_tokens():
    state, view, native = fixture()
    expected = deck_prior(native, 1)
    assert dict(expected) == dict(knight=13, victory_point=4, road_building=1, year_of_plenty=1)
    assert deck_prior(view, 1) != expected
    assert deck_prior(replace(view, events=native.events[-48:]), 1) != expected
    corrected = scoring_view(view, state, "b")
    assert deck_prior(corrected, 1) == expected
    state["players"][3].update(devCards={"yearOfPlenty": 1}, hand={"wood": 5})
    assert scoring_view(view, state, "b") == corrected
    with pytest.raises(ValueError):
        scoring_view(corrected, state, "b")


def test_refuse_mismatches():
    state, view, _ = fixture()
    with pytest.raises(ValueError):
        scoring_view(view, state, "a")
    state["devCardDeck"]["remaining"] = 19
    with pytest.raises(ValueError):
        scoring_view(view, state, "b")
    state["devCardDeck"]["remaining"] = 18
    state["players"][2]["playedDevCards"]["monopoly"] = 3
    with pytest.raises(ValueError):
        scoring_view(view, state, "b")


def test_real_heads_recover_native_purchase_scores():
    if not all(
        (ROOT / path).exists()
        for path in (
            "runs/polished.npz",
            "runs/u500.npz",
            "checkpoints/u158.npz",
            "checkpoints/value_tiles_va_t12s.npz",
        )
    ):
        pytest.skip("requires release and polished exports")
    state, view, native = fixture()
    plans = [[], [dict(type="buy_development")]]
    from catan_ai.local_checkpoint import select_parameter_checkpoint

    select_parameter_checkpoint()
    bot = NativeCritic(172, use_polish=False)
    zero = ZeroValue(172, use_polish=True)
    zero.prior = True
    root = bot._world(native)
    expected = [b._score_sequences(native, 1, plans, root) for b in (bot, zero)]
    actual = paired_scores(bot, critic(), view, state, "b", plans, native.events[-48:])
    from scripts.joint_polished import score

    old = [bot._score_sequences(view, 1, plans), score(critic(), view, plans, bot._world(view), native.events[-48:])]
    for a, b, c in zip(expected, actual, old, strict=True):
        assert len(a) == len(b) == len(c) == 2
        assert a[0][1] == b[0][1] == c[0][1]
        assert a[1][1] == b[1][1] != c[1][1]
        print("purchase logits", c[1][1], b[1][1])
