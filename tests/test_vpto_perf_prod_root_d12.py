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


def test_preserves_vpto_offer_picker_and_steal_dispatch():
    pytest.importorskip('torch')
    from scripts.joint_rank import ServingPlanner
    from scripts.trade_answers_r15 import answer_class
    from scripts.value_heuristics_r16 import vh_class
    from scripts.value_placement import placement_class
    from scripts.vpto_perf_picker import accelerated_class
    from scripts.vpto_perf_v3 import fast_class

    base = compose(ServingPlanner, 'D1+D2')
    stack = placement_class(vh_class(answer_class(base, 'value'), 'to'), True)
    for cls in (accelerated_class(stack), fast_class(stack), fast_class(stack, record_eager=True)):
        bot = object.__new__(cls)
        install(bot)
        for name in ('choose', 'ranked_offers', '_pick', '_score_sequences', '_score_steals', '_argmax'):
            assert getattr(type(bot), name) is getattr(cls, name)
        assert bot.TA == 'value' and bot.VH == 'to' and bot.VPLACE


def test_refuse_to_bypass_recording_hook():
    pytest.importorskip('torch')
    from scripts.s0_recorder import recording_class

    cls = compose(recording_class(capture_extra=True), 'D1+D2')
    bot = object.__new__(cls)
    with pytest.raises(ValueError, match='scorer order'):
        install(bot)
    assert type(bot) is cls
