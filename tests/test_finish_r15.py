"""Release 15 finishing (scripts/finish_r15.py): exact this-turn wins, follow-through, the next-turn rule and the
information boundary. Numpy-free: the mixin is composed over a stub planner; the Release 15 seat itself is covered by
tests/test_r15_fin_seat.py."""
from copy import deepcopy
from pathlib import Path
import sys

from catan_ai.card_planner import resource_estimates
from catan_ai.engine import Game, Resource
from catan_ai.observation import Observation
from catan_ai.tactical import public_projection

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import finish_r15 as fr  # noqa: E402


def position(cities=(0, 2, 4), settlements=(6, 8, 10), **hand):
    game = Game.new(['a', 'b', 'c', 'd'], 1467900)
    game.phase, game.turn = 'actions', 8
    player = game.players[0]
    player.cities, player.settlements = set(cities), set(settlements)
    player.resources.update({Resource.ORE: 2, Resource.GRAIN: 1, Resource.BRICK: 8})
    player.resources.update({Resource(k): v for k, v in hand.items()})
    return game


def view_of(game, seat=0):
    return Observation.from_game(game, seat, include_events=False)


class Stub:
    """A served planner: ends the turn when it can, else the first legal action; counts its calls."""

    def __init__(self):
        self.calls = 0

    def choose(self, view, seat):
        self.calls += 1
        return next((a for a in view.actions if a['type'] == 'end_turn'), view.actions[0])

    def _world(self, view):   # the card-counted world, as unified_planner.UnifiedPlanner._world builds it
        game = public_projection(view)
        game.robber_tile = view.robber_tile
        estimates = resource_estimates(view.events)
        for s, player in enumerate(game.players):
            if s != view.seat:
                player.resources = {r: estimates[s][r] for r in Resource}
                player.development = [('knight', -1)] * view.players[s].development_count
        return game

    def admission_identity(self):
        return {}


def fin(on=True):
    return fr.finish_class(Stub, on)()


def play_out(game, bot, limit=20):
    """Ask ``bot`` until the turn ends or someone wins; every action must be legal when it is played."""
    actions = []
    while game.winner is None and game.phase == 'actions' and len(actions) < limit:
        view = view_of(game)
        action = bot.choose(view, 0)
        assert action in view.actions and action in game.legal_actions(0), action
        actions.append(action)
        game.apply(0, action)
    return actions


def test_trade_then_build_win_is_found_followed_legally_and_private():
    game = position()
    game.players[1].resources[Resource.WOOL] = 2
    altered = deepcopy(game)
    altered.deck.reverse()
    altered.players[1].resources[Resource.WOOL] = 0
    altered.players[1].resources[Resource.LUMBER] = 2
    view, other = view_of(game), view_of(altered)
    assert view == other   # the hidden difference is not in the player-facing state
    before = deepcopy(view)
    plan, info = fr.exact_win(view, 0)
    assert plan == fr.exact_win(other, 0)[0] and view == before and not info['capped']
    assert [a['type'] for a in plan] == ['bank_trade', 'bank_trade', 'build_city']
    bot = fin()
    played = play_out(game, bot)
    assert played == plan and game.winner == 0
    assert bot.calls == 0 and bot.fin_stats['exact_plans'] == 1 and bot.fin_stats['followed'] == 2


def test_victory_point_card_in_hand_counts():
    game = position(cities=(0, 2), settlements=(4, 6, 8, 10), ore=3, grain=2, brick=0)   # 8 public points
    assert fr.exact_win(view_of(game), 0)[0] == []                         # a city makes 9, not 10
    game.players[0].development.append(('victory_point', 0))
    plan, _ = fr.exact_win(view_of(game), 0)
    assert plan == [{'type': 'build_city', 'vertex': plan[0]['vertex']}]
    game.apply(0, plan[0])
    assert game.winner == 0


def test_year_of_plenty_then_city():
    game = position(ore=1, grain=2, brick=0)
    game.players[0].development.append(('year_of_plenty', 0))
    plan, _ = fr.exact_win(view_of(game), 0)
    assert plan[0]['type'] == 'play_development' and plan[0]['card'] == 'year_of_plenty'
    assert plan[-1]['type'] == 'build_city'
    assert play_out(game, fin()) == plan and game.winner == 0


def test_knight_wins_before_the_roll_and_with_a_city():
    game = position(cities=(0, 2), settlements=(4, 6), brick=0)   # 6 points
    game.players[0].development.append(('victory_point', 0))     # 7
    game.players[0].development.append(('knight', 0))
    game.players[0].knights = 2
    game.players[0].resources.update({Resource.ORE: 3, Resource.GRAIN: 2})
    plan, _ = fr.exact_win(view_of(game), 0)
    assert {a['type'] for a in plan} == {'build_city', 'play_development'} and len(plan) == 2
    assert play_out(game, fin()) == plan and game.winner == 0
    pre = position(cities=(0, 2, 4), settlements=(6, 8), brick=0)   # 8 points, largest army wins pre-roll
    pre.phase = 'roll'
    pre.players[0].development.append(('knight', 0))
    pre.players[0].knights = 2
    plan, _ = fr.exact_win(view_of(pre), 0)
    assert plan == [{'type': 'play_development', 'card': 'knight'}]


def test_uncertain_lines_are_not_exact():
    game = position()
    game.players[1].resources[Resource.GRAIN] = 18      # the bank may hold no grain: trades for grain unsupported
    assert fr.exact_win(view_of(game), 0)[0] == []
    mono = position(ore=0, grain=2, brick=0)
    mono.players[0].development.append(('monopoly', 0))
    mono.players[1].resources[Resource.ORE] = 5          # monopoly would win, but opponents' hands are estimates
    assert fr.exact_win(view_of(mono), 0)[0] == []
    buy = position(ore=4, grain=3, brick=0, wool=1)
    buy.players[0].cities, buy.players[0].settlements = {0, 2}, {4, 6, 8}   # 7: a city makes 8; a draw is a guess
    assert fr.exact_win(view_of(buy), 0)[0] == []
    low = position(cities=(0, 2), settlements=(4,), ore=3, grain=2, brick=0)   # 5 points: below EXACT_POINTS
    assert fr.exact_win(view_of(low), 0) == ([], {'nodes': 0, 'capped': False})


def test_follow_through_drops_an_illegal_step_and_replans():
    game = position()
    bot = fin()
    first = bot.choose(view_of(game), 0)
    assert first['type'] == 'bank_trade'
    game.apply(0, first)
    game.players[0].resources[Resource.BRICK] = 0       # the stored second trade is no longer legal
    action = bot.choose(view_of(game), 0)
    assert action in game.legal_actions(0)
    assert bot.fin_stats['dropped'] == 1 and bot._fin_plan is None and bot.calls == 1


def test_off_is_the_served_planner_and_low_points_never_search():
    game = position()
    off, base = fin(False), Stub()
    for g in (game, position(cities=(0,), settlements=(2,))):
        view = view_of(g)
        assert off.choose(view, 0) == base.choose(view, 0)
    assert not hasattr(off, 'fin_stats') or off.fin_stats['exact_checks'] == 0
    low = position(cities=(0,), settlements=(2,))
    bot = fin()
    assert bot.choose(view_of(low), 0) == Stub().choose(view_of(low), 0)
    assert bot.fin_stats['exact_checks'] == 0 and bot.fin_stats['next_checks'] == 0


def test_next_turn_rule_overrides_only_past_the_margin(monkeypatch):
    game = position(cities=(0, 2), settlements=(4, 6, 8, 10), ore=0, grain=0, brick=1, lumber=1)   # 8, no exact win
    view = view_of(game)
    end = {'type': 'end_turn'}
    other = next(a for a in view.actions if a['type'] != 'end_turn')
    for best, want in ((.20, end), (.26, other)):
        monkeypatch.setattr(fr, 'next_turn', lambda w, v, s, served, b=best: {
            'served': .2, 'best': b, 'action': dict(other), 'n': 2})
        bot = fin()
        assert bot.choose(view, 0) == want
        assert bot.fin_stats['next_checks'] == 1 and bot.fin_stats['next_overrides'] == (want != end)


def test_next_turn_values_are_probabilities_and_ignore_hidden_hands():
    game = position(cities=(0, 2), settlements=(4, 6, 8, 10), ore=2, grain=1, brick=4)
    altered = deepcopy(game)
    altered.deck.reverse()
    for s in (1, 2, 3):
        hand = altered.players[s].resources
        hand[Resource.WOOL], hand[Resource.ORE] = hand[Resource.ORE] + 3, hand[Resource.WOOL]
        game.players[s].resources[Resource.WOOL] += 3
    view, hidden = view_of(game), view_of(altered)
    assert view == hidden
    got = fr.next_turn(Stub()._world(view), view, 0, {'type': 'end_turn'})
    assert got == fr.next_turn(Stub()._world(hidden), hidden, 0, {'type': 'end_turn'})
    assert 0 <= got['served'] <= got['best'] <= 1 and got['action'] in view.actions
    d = fr.finish_decision(Stub(), view, 0, {'type': 'end_turn'})
    assert d['kind'] == 'next' and d['served_p'] == got['served'] and d['best_p'] == got['best']
