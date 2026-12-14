"""Opt-in development-card variants of Release 13 (src/catan_ai/devcard_planner.py) and their predeclared screens
(experiments/devcard-*-dev.json): registry, defaults unchanged, legality, the information boundary and the
declarations.

Game tests need NumPy and the local P1 and t12s weights (``checkpoints/value_tiles_va_{p1,t12s}.npz``, never
committed); they compose the mixin onto the T12s planner with E and T on (Release 13's base without the hybrid
policy prior). The Release 13 tests also need torch and ``checkpoints/u158.npz``."""
import json
import random
import sys
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import devcard_planner as dc  # noqa: E402
from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('p1', 't12s'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local P1 + t12s weights')
DECLS = {arm: ROOT / 'experiments' / f'devcard-{arm}-dev.json' for arm in ('d1', 'd2', 'd12')}
R13 = 'planner_hybrid_158k'


def base():
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
    return type('T12sET', (OpenHexTunedP1T12sPlanner,), {'E': True, 'T': True})


def bot(switches, seed):
    return dc.compose(base(), switches)(random.Random(seed))


def play(policies, seed, max_decisions=3000, on_decision=None):
    game = Game.new([f'p{s}' for s in range(4)], seed)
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
def test_registry_names_switches_and_never_served():
    from catan_ai import api, hybrid_serving
    from catan_ai.bots import DEVCARD
    assert DEVCARD == dc.NAMES
    assert set(DEVCARD.values()) == {'D1', 'D2', 'D1+D2'}
    for name in DEVCARD:
        assert name not in hybrid_serving.RELEASES and name not in api.CHECKPOINT_POLICIES
    assert hybrid_serving.PRIMARY == R13


def test_switch_parsing():
    class Base:
        pass
    assert dc.compose(Base, 'D1+D2').D1 and dc.compose(Base, 'D1+D2').D2
    assert not dc.compose(Base, '').D1 and not dc.compose(Base, '').D2
    with pytest.raises(ValueError):
        dc.compose(Base, 'D3')
    with pytest.raises(ValueError):
        dc.make('')


def test_dev_completions_trade_surplus_only():
    class View:
        rates = {r: 4 for r in Resource}
    hand = {Resource.BRICK: 5, Resource.LUMBER: 0, Resource.WOOL: 1, Resource.GRAIN: 1, Resource.ORE: 0}
    out = dc.DevCardMixin._dev_completions(View, hand, [Resource.ORE])
    assert out == [[{'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}]]
    assert dc.DevCardMixin._dev_completions(View, hand, [Resource.ORE, Resource.ORE]) == []


# ------------------------------------------------------------------------------------------------ games
@needs_model
@pytest.mark.parametrize('seed', [21])
def test_all_switches_off_is_the_base_action_for_action(seed):
    a = [base()(random.Random(seed * 17 + s + 1)) for s in range(4)]
    b = [bot('', seed * 17 + 1)] + [base()(random.Random(seed * 17 + s + 1)) for s in range(1, 4)]
    g1, t1 = play(a, seed)
    g2, t2 = play(b, seed)
    assert t1 == t2 and g1.winner == g2.winner
    assert b[0].dev_stats == {k: 0 for k in b[0].dev_stats}


@needs_model
def test_every_variant_action_is_legal_and_the_switches_act():
    seen = {'buys': 0, 'plays': 0}
    stats = {}
    for seed, switches in ((12, 'D1+D2'), (13, 'D1+D2'), (14, 'D1'), (14, 'D2')):
        pol = [bot(switches, seed)] + [base()(random.Random(seed * 17 + s + 1)) for s in range(1, 4)]

        def check(game, seat, view, action):
            if seat != 0:
                return
            if action['type'] != 'offer_trade':
                assert action in view.legal_actions(seat), action
            seen['buys'] += action['type'] == 'buy_development'
            seen['plays'] += action['type'] == 'play_development'
        play(pol, seed, on_decision=check)
        for k, v in pol[0].dev_stats.items():
            stats[k] = stats.get(k, 0) + v
    assert stats['d1_plans'] > 0 and stats['d2_plans'] > 0, stats
    assert seen['buys'] > 0 and seen['plays'] > 0, seen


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
        hand = {r: 0 for r in Resource}
        for r in pool[:n]:
            hand[r] += 1
        pool = pool[n:]
        other.players[s].resources = hand
        other.players[s].development = [(rng.choice(kinds), bought) for _, bought in other.players[s].development]
    return other


@needs_model
def test_plans_and_choices_read_public_information_and_our_hand_only():
    """Redealing opponents' hidden hands and development cards at equal counts changes neither the D1/D2 candidate
    plans nor the D1+D2 choice."""
    rng = random.Random(9)
    checked = changed = dev_changed = 0
    pol = [base()(random.Random(77 * 17 + s + 1)) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], 77)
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
            a, b = bot('D1+D2', 3), bot('D1+D2', 3)
            if view.phase == 'actions':
                seqs = a._openhex_sequences(view, seat)
                assert seqs == b._openhex_sequences(v2, seat)
                scored_a = [(s, v) for s, v, _ in a._score_sequences(view, seat, seqs)]
                scored_b = [(s, v) for s, v, _ in b._score_sequences(v2, seat, seqs)]
                assert scored_a == scored_b
            assert bot('D1+D2', 3).choose(view, seat) == bot('D1+D2', 3).choose(v2, seat)
            checked += 1
        game.apply(seat, pol[seat].choose(view, seat))
    assert checked >= 30 and changed > 0 and dev_changed > 0


@needs_model
def test_knight_plans_average_the_steal_over_the_victims_estimated_hand():
    """A knight plan's steal is scored over the victim's card-counted hand: weights sum to one and each variant moves
    exactly one card of that resource to us."""
    pol = [base()(random.Random(5 * 17 + s + 1)) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], 5)
    found = 0
    while game.winner is None and found < 3 and len(game.events) < 4000:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        knight = next((a for a in view.actions if a['type'] == 'play_development' and a['card'] == 'knight'), None)
        if knight is not None and view.phase == 'actions':
            b = bot('D2', 1)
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


@needs_model
@pytest.mark.parametrize('switches', ['D2', 'D1+D2'])
def test_year_of_plenty_then_purchase_is_a_candidate(switches):
    """#335 HOLD: the card-counted world has no deck, so a purchase after a play must come from the public remaining
    count and the post-play hand. With one ore, Year of Plenty for wool and grain then a purchase is a plan (D2 alone
    too), it is the only Year of Plenty purchase shape, and the variant's choice stays legal."""
    game, seat, view = _yop_one_ore(base())
    b = bot(switches, 3)
    plans = b._play_plans(view, seat) if switches == 'D2' else b._openhex_sequences(view, seat)
    buys = _yop_buys(plans)
    assert buys and {tuple(sorted(p[0]['resources'])) for p in buys} == {('grain', 'wool')}
    assert len(buys) == len({json.dumps(p, sort_keys=True) for p in buys})
    scored = b._score_sequences(view, seat, buys)
    assert scored and all(v == v for _, v, _ in scored)    # scored as a marginalized purchase
    action = bot(switches, 3).choose(view, seat)
    assert action in view.legal_actions(seat) or action['type'] == 'offer_trade'


@needs_model
@pytest.mark.parametrize('switches', ['D2', 'D1+D2'])
def test_no_purchase_plan_once_the_public_deck_is_exhausted(monkeypatch, switches):
    game, seat, view = _yop_one_ore(base())
    bought = sum((e.get('action') or {}).get('type') == 'buy_development' for e in view.events)
    monkeypatch.setattr(dc, 'DECK_SIZE', bought)       # every card is publicly accounted for
    b = bot(switches, 3)
    plans = b._play_plans(view, seat) if switches == 'D2' else b._openhex_sequences(view, seat)
    assert plans and not any(a['type'] == 'buy_development' for p in plans for a in p)


# ------------------------------------------------------------------------------------------------ Release 13
def _r13_ready():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return (ROOT / 'checkpoints' / 'u158.npz').exists() and HAVE_WEIGHTS


needs_r13 = pytest.mark.skipif(not _r13_ready(), reason='needs torch, numpy and the local Release 13 weights')


@needs_r13
def test_release13_variants_compose_with_the_served_planner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from catan_ai import hybrid_serving as hs
    from catan_ai.bots import make_policy
    from scripts.joint_rank import ServingPlanner
    for name, switches in dc.NAMES.items():
        policy = make_policy(name, 1)
        assert isinstance(policy, ServingPlanner) and isinstance(policy, dc.DevCardMixin)
        assert policy.joint_sha256 == hs.RELEASES[hs.PRIMARY][1] and policy.cfg == hs.PICKER
        assert policy.admission_identity()['devcard'] == switches
    served = make_policy(R13, 1)
    assert not isinstance(served, dc.DevCardMixin)


@needs_r13
def test_release13_d12_plays_legal_moves():
    from catan_ai.bots import make_policy
    pol = [make_policy('planner_hybrid_158k_d12', 1)] + [make_policy(R13, s) for s in (2, 3, 4)]

    def check(game, seat, view, action):
        if seat == 0 and action['type'] != 'offer_trade':
            assert action in view.legal_actions(seat), action
    game, _ = play(pol, 13, on_decision=check)
    assert game.winner is not None and pol[0].dev_stats['d2_plans'] > 0


@needs_r13
def test_release13_d2_alone_adds_the_post_play_purchase():
    from catan_ai.bots import make_policy
    _, seat, view = _yop_one_ore(base())
    assert _yop_buys(make_policy('planner_hybrid_158k_d2', 1)._play_plans(view, seat))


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
