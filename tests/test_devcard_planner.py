"""Release 14's development-card layer (src/catan_ai/devcard_planner.py) and its predeclared screens
(experiments/devcard-*-dev.json): legality, the information boundary and the declarations.

Games run on random value nets (``synthetic_nets``) under the T12s planner, Release 14's base without its policy net."""
import json
import random
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from catan_ai import devcard_planner as dc
from catan_ai.engine import Game, Resource
from catan_ai.observation import Observation

pytestmark = pytest.mark.usefixtures('fitted')

DECLS = {arm: ROOT / 'experiments' / f'devcard-{arm}-dev.json' for arm in ('d1', 'd2', 'd12')}
R13 = 'planner_hybrid_158k'


@pytest.fixture(autouse=True)
def nets(monkeypatch):
    pytest.importorskip('numpy')
    import synthetic_nets
    synthetic_nets.install_value_nets(monkeypatch)


def base():
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
    return OpenHexTunedP1T12sPlanner


def bot(seed):
    return dc.layered(base())(random.Random(seed))


def deal(seed):
    """A new game in which every seat already holds a playable card of each kind: random nets seldom buy one."""
    game = Game.new([f'p{s}' for s in range(4)], seed)
    for player in game.players:
        player.development = [(card, -1) for card in ('knight', 'road_building', 'year_of_plenty', 'monopoly')]
    return game


def play(policies, seed, max_decisions=600, on_decision=None):
    game = deal(seed)
    trace = []
    while game.winner is None and len(trace) < max_decisions:
        seat = game.current
        view = Observation.for_policy(game, seat, policies[seat])
        action = policies[seat].choose(view, seat)
        if on_decision is not None:
            on_decision(game, seat, view, action)
        trace.append((seat, view.phase, json.dumps(action, sort_keys=True)))
        game.apply(seat, action)
    return game, trace


# ------------------------------------------------------------------------------------------------ pure


def test_dev_completions_trade_surplus_only():
    class View:
        rates = dict.fromkeys(Resource, 4)
    hand = {Resource.BRICK: 5, Resource.LUMBER: 0, Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 0}
    out = dc.DevCardMixin._dev_completions(View, hand, [Resource.ORE])
    assert out == [[{'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}]]
    assert dc.DevCardMixin._dev_completions(View, hand, [Resource.ORE, Resource.ORE]) == []


# ------------------------------------------------------------------------------------------------ games
def test_every_action_is_legal_and_both_kinds_of_plan_appear():
    played, stats = set(), {}
    for seed in (12, 13):
        pol = [bot(seed)] + [base()(random.Random(seed * 17 + s + 1)) for s in range(1, 4)]

        def check(game, seat, view, action):
            if seat != 0:
                return
            if action['type'] != 'offer_trade':
                assert action in view.legal_actions(seat), action
            played.add(action.get('card'))
        play(pol, seed, on_decision=check)
        for k, v in pol[0].dev_stats.items():
            stats[k] = stats.get(k, 0) + v
    assert stats['d1_plans'] > 0 and stats['d2_plans'] > 0, stats
    assert len(played - {None}) >= 2, played     # a random net never values a purchase enough to buy


def _scramble(game, seat, rng):
    """The same public position with the other seats' resource cards redealt among them at equal hand sizes and
    their unplayed development cards replaced by other card types at equal counts."""
    other = deepcopy(game)
    seats = [s for s in range(4) if s != seat]
    pool = [r for s in seats for r, n in other.players[s].resources.items() for _ in range(n)]
    rng.shuffle(pool)
    kinds = ['knight', 'victory_point', 'road_building', 'year_of_plenty', 'monopoly']
    for s in seats:
        n = sum(other.players[s].resources.values())
        hand = dict.fromkeys(Resource, 0)
        for r in pool[:n]:
            hand[r] += 1
        pool = pool[n:]
        other.players[s].resources = hand
        other.players[s].development = [(rng.choice(kinds), bought) for _, bought in other.players[s].development]
    return other


def test_plans_and_choices_read_public_information_and_our_hand_only():
    """Redealing opponents' hidden hands and development cards at equal counts changes neither the
    candidate plans nor the choice."""
    rng = random.Random(9)
    checked = changed = dev_changed = 0
    pol = [base()(random.Random(77 * 17 + s + 1)) for s in range(4)]
    game = deal(77)
    while game.winner is None and checked < 40:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        decision = (view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions)) or (
            view.phase == 'roll' and any(a['type'] == 'play_development' for a in view.actions))
        if decision:
            hidden = _scramble(game, seat, rng)
            changed += any(hidden.players[s].resources != game.players[s].resources for s in range(4) if s != seat)
            dev_changed += any(hidden.players[s].development != game.players[s].development
                               for s in range(4) if s != seat)
            v2 = Observation.for_policy(hidden, seat, pol[seat])
            a, b = bot(3), bot(3)
            if view.phase == 'actions':
                seqs = a._openhex_sequences(view, seat)
                assert seqs == b._openhex_sequences(v2, seat)
                scored_a = [(s, v) for s, v, _ in a._score_sequences(view, seat, seqs)]
                scored_b = [(s, v) for s, v, _ in b._score_sequences(v2, seat, seqs)]
                assert scored_a == scored_b
            assert bot(3).choose(view, seat) == bot(3).choose(v2, seat)
            checked += 1
        game.apply(seat, pol[seat].choose(view, seat))
    assert checked >= 30 and changed > 0 and dev_changed > 0


def test_knight_plans_average_the_steal_over_the_victims_estimated_hand():
    """A knight plan's steal is scored over the victim's card-counted hand: weights sum to one and each variant moves
    exactly one card of that resource to us."""
    pol = [base()(random.Random(5 * 17 + s + 1)) for s in range(4)]
    game = deal(5)
    found = 0
    while game.winner is None and found < 3 and len(game.events) < 4000:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        knight = next((a for a in view.actions if a['type'] == 'play_development' and a['card'] == 'knight'), None)
        if knight is not None and view.phase == 'actions':
            b = bot(1)
            world = b._world(view)
            plans = [p for p in b._knight_plans(world, seat, knight) if p[-1]['type'] == 'steal']
            for plan in plans:
                victim = plan[-1]['victim']
                before = world.players[seat].resources
                (seq, value, after), = b._score_steals(seat, [plan], world)
                assert seq is plan and value == value
                assert after.players[seat].knights == world.players[seat].knights + 1
                assert sum(after.players[seat].resources.values()) == pytest.approx(sum(before.values()) + 1)
                assert after.players[victim] is not None
                found += 1
        game.apply(seat, pol[seat].choose(view, seat))
    assert found > 0


def _yop_one_ore(base_cls, seed=172, turn=10):
    """Codex's #335 repro shape: seed 172, our actions phase from turn ``turn`` on, a hand of one ore and a playable Year
    of Plenty, the real deck untouched. Returns (game, seat, view)."""
    pol = [base()(random.Random(seed * 17 + s + 1)) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], seed)
    while game.winner is None:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        if view.phase == 'actions' and view.turn >= turn and not game.played_development:
            game.players[seat].resources = {r: int(r == Resource.ORE) for r in Resource}
            game.players[seat].development = [('year_of_plenty', game.turn - 1)]
            view = Observation.for_policy(game, seat, pol[seat])
            assert any(a['type'] == 'play_development' and a['card'] == 'year_of_plenty' for a in view.actions)
            assert not any(a['type'] == 'buy_development' for a in view.actions) and len(game.deck) > 0
            return game, seat, view
        game.apply(seat, pol[seat].choose(view, seat))
    raise AssertionError('no actions phase reached')


def _yop_buys(plans):
    return [p for p in plans if p and p[0].get('card') == 'year_of_plenty' and p[-1]['type'] == 'buy_development']


def test_year_of_plenty_then_purchase_is_a_candidate():
    """#335 HOLD: the card-counted world has no deck, so a purchase after a play must come from the public remaining
    count and the post-play hand. With one ore, Year of Plenty for wool and grain then a purchase is a plan, it is the only Year of Plenty purchase shape, and the choice stays legal."""
    game, seat, view = _yop_one_ore(base())
    b = bot(3)
    plans = b._openhex_sequences(view, seat)
    buys = _yop_buys(plans)
    assert buys and {tuple(sorted(p[0]['resources'])) for p in buys} == {('grain', 'wool')}
    assert len(buys) == len({json.dumps(p, sort_keys=True) for p in buys})
    scored = b._score_sequences(view, seat, buys)
    assert scored and all(v == v for _, v, _ in scored)    # scored as a marginalized purchase
    action = bot(3).choose(view, seat)
    assert action in view.legal_actions(seat) or action['type'] == 'offer_trade'


def test_no_purchase_plan_once_the_public_deck_is_exhausted(monkeypatch):
    game, seat, view = _yop_one_ore(base())
    bought = sum((e.get('action') or {}).get('type') == 'buy_development' for e in view.events)
    monkeypatch.setattr(dc, 'DECK_SIZE', bought)       # every card is publicly accounted for
    b = bot(3)
    plans = b._openhex_sequences(view, seat)
    assert plans and not any(a['type'] == 'buy_development' for p in plans for a in p)


# ------------------------------------------------------------------------------------------------ Release 13


# ------------------------------------------------------------------------------------------------ declarations
@pytest.mark.parametrize('arm', sorted(DECLS))
def test_declarations_fields_gates_and_power(arm):
    from catan_ai.power import check_design  # noqa: F401  (the evaluator's planner; arena.check_power wraps it)
    from tools.openhex.arena import check_power
    cfg = json.loads(DECLS[arm].read_bytes())
    assert cfg['kind'] == 'openhex-arena' and cfg['role'] == 'dev' and cfg['status'] in ('predeclared', 'ready')
    name = {'d1': 'planner_hybrid_158k_d1', 'd2': 'planner_hybrid_158k_d2', 'd12': 'planner_hybrid_158k_d12'}[arm]
    greedy = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
    seats = {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}
    assert seats == {'prod-arm': (f'ours:{name}', [f'ours:{R13}'] * 3), 'prod-ctl': (f'ours:{R13}', [f'ours:{R13}'] * 3),
                     'crl-arm': (f'ours:{name}', [greedy] * 3), 'crl-ctl': (f'ours:{R13}', [greedy] * 3)}
    assert cfg['multiplicity'] == 3 and cfg['analysis']['alpha'] == pytest.approx(.05 / 3)
    assert [(g['field'], g['candidate'], g['control']) for g in cfg['gates']] == [
        ('F-prod', 'prod-arm', 'prod-ctl'), ('F-crl', 'crl-arm', 'crl-ctl')]
    for gate in cfg['gates']:
        assert gate['min_point'] == 0.015 and gate['min_lcb'] == 0.0
        assert gate['alternative'] > gate['min_point']
    assert cfg['power']['power'] >= 0.8 and cfg['power']['alternative_effect'] > 0.015
    check_power(cfg)   # refuses an underpowered design
    assert 'native' in cfg['transfer_check'] and '#318' in cfg['transfer_check']


def test_declaration_seed_blocks_are_disjoint():
    blocks = sorted(tuple(json.loads(p.read_bytes())['seeds']) for p in DECLS.values())
    for (a, n), (b, _) in zip(blocks, blocks[1:]):
        assert a + n <= b
