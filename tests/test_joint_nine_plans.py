from dataclasses import replace
import math
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_nine_plans as m  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.tactical import public_projection  # noqa: E402


class Fake:
    _world = staticmethod(public_projection)

    def _logits(self, rows):
        return [math.log(3)] * len(rows)

    def encode(self, graphs, history):
        assert not graphs[:, m.GLOBAL, 11].any()
        assert history.shape == (len(graphs), 48)
        return graphs

    def value(self, x):
        return torch.zeros((len(x), 4))


def fixture():
    game = Game.new(list("abcd"), 172)
    game.current = 0
    game.phase = "actions"
    game.turn = 62
    game.setup_index = 8
    game.rolled = 5
    me = game.players[0]
    me.cities = {0, 12, 28}
    me.settlements = {50, 40}
    me.development = [("victory_point", 12)]
    game.deck.remove("victory_point")
    me.resources = dict.fromkeys(me.resources, 4)
    return Observation.from_game(game, 0)


def test_draw_calibration_and_forced_win():
    view = fixture()
    city = next(x for x in view.actions if x["type"] == "build_city")
    trade = next(x for x in view.actions if x["type"] == "bank_trade")
    buy = {"type": "buy_development"}
    plans = [[], [city], [buy], [trade, buy]]
    scored = m.score(Fake(), Fake(), view, plans)
    assert [s for s, v in scored] == plans
    stop = scored[0][1]
    assert stop == pytest.approx(
        (
            0.75,
            0.25,
            1 / (1 + math.exp(-0.4260697616700334 - 0.9256522336742509 * math.log(3))),
            1 / (1 + math.exp(-0.21722541082919042)),
        )
    )
    assert scored[1][1] == (1.0,) * 4
    for _, v in scored[2:]:
        assert v == pytest.approx([(4 + 20 * x) / 24 for x in stop])


def test_limits():
    view = fixture()
    fake = Fake()
    with pytest.raises(ValueError, match="suffix"):
        m.score(fake, fake, view, [[], [{"type": "buy_development"}] * 2])
    with pytest.raises(ValueError, match="missing immediate"):
        m.score(fake, fake, view, [])
    with pytest.raises(ValueError, match="own nine"):
        m.score(fake, fake, replace(view, players=(replace(view.players[0], public_points=7), *view.players[1:])), [[]])
    with pytest.raises(ValueError, match="unfiltered"):
        m.score(fake, fake, replace(view, players=(view.players[0],) * 4), [[]])
    with pytest.raises(ValueError, match="invalid"):
        m.predictions(math.nan, 0.5)


def test_empty_deck_and_incomplete_free_roads():
    view = fixture()
    trade = next(x for x in view.actions if x["type"] == "bank_trade")
    empty = replace(view, events=({"seat": 2, "action": {"type": "buy_development"}},) * 25)
    with pytest.raises(ValueError, match="empty public deck"):
        m.score(Fake(), Fake(), empty, [[], [trade, {"type": "buy_development"}]])
    road = {"type": "play_development", "card": "road_building"}
    me = replace(
        view.players[0], development=("victory_point", "road_building"), development_turns=(12, 13), development_count=2
    )
    rich = replace(view, players=(me, *view.players[1:]), actions=(*view.actions, road))
    assert road in public_projection(rich).legal_actions(0)
    assert len(m.score(Fake(), Fake(), rich, [[], [road]])) == 1


@pytest.mark.skipif(not os.getenv("NINE_PLAN_FIXTURE"), reason="requires Cython, Tiles and selective exports")
def test_matched_native_scorers():
    from scripts.joint_native_critic import NativeCritic
    from scripts.joint_tuned_critic import load
    from scripts.joint_plan_panel import PRECISION
    from scripts.trace_hash import float32_identity
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.tiles_value import use_tiles_dtype

    select_parameter_checkpoint()
    with use_tiles_dtype("float32"):
        bot = NativeCritic(172, use_polish=False)
    assert not bot.load_error and float32_identity(bot) == PRECISION
    tuned = load(Path(os.environ["NINE_PLAN_FIXTURE"]))
    view = fixture()
    trade = next(x for x in view.actions if x["type"] == "bank_trade")
    city = next(x for x in view.actions if x["type"] == "build_city")
    buy = {"type": "buy_development"}
    plans = [[], [trade], [trade, buy], [buy], [city]]
    got = m.score(bot, tuned, view, plans)
    base = bot._score_sequences(view, 0, plans, bot._world(view))
    other = m.polished.score(tuned, replace(view, setup_index=0), plans, bot._world(view), view.events)
    for (seq, values), (a, z, _), (b, q, _) in zip(got, base, other, strict=True):
        assert seq == a == b
        expected = [1.0 if x == math.inf else m.sigmoid(x) for x in (z, q)]
        assert values[:2] == pytest.approx(expected, abs=1e-6)
