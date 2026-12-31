"""Every seat of ours, played on random networks: the layers compose, stay legal and repeat, and the fast paths choose
exactly what the plain ones do. Strength needs the real weights; wiring does not."""
from dataclasses import replace
from functools import lru_cache
import os

import pytest

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(name, '1')
pytest.importorskip('torch')

import synthetic_nets
from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND, RESOURCES, Game
from catan_ai.observation import Observation
from scripts.seats import C02V, Closer, Fast, Stock, Swap, build
from scripts.value_swap_seat import RELEASE_14, RELEASE_16, RELEASE_18

pytestmark = pytest.mark.skipif(BACKEND != 'python', reason='the compositions do not depend on the engine build')
T15C, DECISIONS = 'checkpoints/value-t15c', 110


@pytest.fixture(autouse=True)
def nets(monkeypatch):
    synthetic_nets.install(monkeypatch)


@lru_cache
def after_setup(seed=5) -> Game:
    game = Game.new(list('abcd'), seed)
    bots = [make_policy('heuristic', seed + i) for i in range(4)]
    while game.phase.startswith('setup'):
        game.apply(game.current, bots[game.current].choose(Observation.from_game(game, game.current), game.current))
    return game


def play(seat) -> tuple[list, list]:
    """(bots, actions) of four copies of ``seat``. ``Game.apply`` refuses an illegal action."""
    game, actions = after_setup().clone(copy_rng=True), []
    bots = [build(seat, i, 'float64') for i in range(4)]
    while game.winner is None and len(actions) < DECISIONS:
        turn = game.current
        action = bots[turn].choose(Observation.for_policy(game, turn, bots[turn]), turn)
        actions.append((turn, action))
        game.apply(turn, action)
    return bots, actions


@pytest.mark.parametrize('seat', [Stock('planner_hybrid_158k_d12'), Swap(T15C, RELEASE_14), Swap(T15C, RELEASE_16),
                                  Closer(C02V), Closer(C02V, turn_net=True)], ids=str)
def test_a_seat_plays_and_repeats(seat):
    bots, actions = play(seat)
    assert play(seat)[1] == actions
    assert {'roll', 'end_turn', 'offer_trade', 'reject_trade'} <= {a['type'] for _, a in actions}
    if isinstance(seat, Closer):
        identity = bots[0].admission_identity()
        assert 'closer_dc' in identity and ('two_nets' in identity) is seat.turn_net
        assert any(bot.cd_diagnostics()['belief_batches'] for bot in bots)


def test_the_fast_planner_and_the_recording_planner_choose_what_the_plain_one_does():
    plain = play(Swap(C02V, RELEASE_18))[1]
    assert play(Fast(C02V))[1] == plain
    assert play(Fast(C02V, full_prior=True))[1] == plain


def test_the_whole_stack_ignores_hidden_cards_even_if_they_leak_into_its_view():
    game = after_setup().clone(copy_rng=True)
    seat = game.current
    game.phase, game.rolled = 'actions', True
    for i, player in enumerate(game.players):
        player.resources = {r: (2 if i == seat else 1) for r in RESOURCES}
    view = Observation.from_game(game, seat)
    leaked = replace(view, players=tuple(
        p if i == seat else replace(p, resources=dict.fromkeys(RESOURCES, 7), development=('victory_point',) * 4)
        for i, p in enumerate(view.players)))
    assert view.players[seat - 1].resources is None and leaked != view
    chosen = [build(Closer(C02V, turn_net=True), 3, 'float64').choose(v, seat) for v in (view, leaked)]
    assert chosen[0] == chosen[1]


def test_one_seat_policy_stays_the_same_when_its_neural_prior_is_off():
    from catan_ai.serving import T12S
    hybrid, plain = make_policy('planner_hybrid_158k', 3), make_policy(T12S, 3)
    hybrid.neural = False
    game = after_setup()
    view = Observation.from_game(game, game.current)
    assert hybrid.choose(view, game.current) == plain.choose(view, game.current)
