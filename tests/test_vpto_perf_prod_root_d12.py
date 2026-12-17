import pytest

from catan_ai.devcard_planner import compose
from catan_ai.engine import Game
from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
from scripts.vpto_perf_prod_root_d12 import install


def test_mixed_steals_and_sibling_order():
    cls = compose(OpenHexTunedP1T12sPlanner, 'D1+D2')
    bot = object.__new__(cls)
    other = object.__new__(cls)
    game = Game.new(list('abcd'), 11)
    seat = game.current
    a, b = game.legal_actions(seat)[:2]
    steal = [{'type': 'steal', 'victim': 1}]
    plans = [[a], steal, [], [b], [b, a]]
    calls = []

    def steals(actor, seqs, world):
        assert actor == seat and world is game and seqs == [steal]
        calls.append(seqs)
        return [(steal, 0.9, game)]

    bot._score_steals = other._score_steals = steals
    bot._logits = other._logits = lambda rows: list(range(len(rows)))
    counts = install(bot, verify=True)

    def run(planner):
        return [(seq, v, w.pending_setup_vertex)
                for seq, v, w in planner._score_sequences(None, seat, plans, game)]

    assert run(bot) == run(other)
    assert len(calls) == 2 and counts == [1, 2]
    assert type(other) is cls
    with pytest.raises(ValueError):
        install(bot)


def test_decline_unknown_scorer():
    class Custom(compose(OpenHexTunedP1T12sPlanner, 'D1+D2')):
        def _score_sequences(self, *args):
            raise AssertionError

    with pytest.raises(ValueError, match='scorer order'):
        install(object.__new__(Custom))
