"""Critic-driven trades on the production bot (src/catan_ai/critic_trades.py) and their predeclared OpenHex screens
(experiments/openhex-critic-trades-{p,a2,pa2}-dev.json): legality of every proposal and answer, the information
boundary, A1/A2 answer rules, equality with production when every switch is off, and the declarations.

Game tests need NumPy and the local T9, P1 and t12s weights (``checkpoints/value_tiles_va_{t9,p1,t12s}.npz``, never
committed)."""
import json
import random
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

from catan_ai import critic_trades as ct  # noqa: E402
from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1', 't12s'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local T9 + P1 + t12s weights')
PROD = 'planner_pv2_tiles_va_p1_oh_et_t12s'
NAMES = {'planner_pv2_tiles_va_p1_oh_et_t12s_ctp': 'P', 'planner_pv2_tiles_va_p1_oh_et_t12s_cta1': 'A1',
         'planner_pv2_tiles_va_p1_oh_et_t12s_cta2': 'A2', 'planner_pv2_tiles_va_p1_oh_et_t12s_ctp_a2': 'P+A2'}
DECLS = {k: ROOT / 'experiments' / f'openhex-critic-trades-{k}-dev.json' for k in ('p', 'a2', 'pa2')}
B, L, W, G, O = Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE


def prod(seed):
    from catan_ai.bots import make_policy
    return make_policy(PROD, seed)


def play(policies, seed, max_decisions=6000, on_decision=None):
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
    from catan_ai import api
    from catan_ai.bots import CRITIC_TRADES
    assert CRITIC_TRADES == NAMES
    served = set(api.NewGame.model_fields['opponent'].annotation.__args__[0].__args__)
    assert not served & set(NAMES) and api.SERVED_POLICY == PROD


def test_switch_parsing():
    with pytest.raises(ValueError, match='unknown critic switches'):
        ct.make('P+X')
    with pytest.raises(ValueError, match='alternative answer policies'):
        type('Both', (ct.CriticTradePlanner,), {'A1': True, 'A2': True})()


def test_offer_shapes_cover_the_four_shapes_over_held_cards():
    hand = {B: 2, L: 1, W: 0, G: 0, O: 0}
    shapes = ct.offer_shapes(hand)
    kinds = {(tuple(sorted(g.values())), tuple(sorted(r.values()))) for g, r in shapes}
    assert kinds == {((1,), (1,)), ((2,), (1,)), ((1,), (2,)), ((1, 1), (1,))}
    for give, get in shapes:
        assert all(hand[r] >= n for r, n in give.items()) and not set(give) & set(get)
    assert sum(1 for g, _ in shapes if g == {B: 2}) == 4 and not any(L in g and g[L] == 2 for g, _ in shapes)
    # 1:1 and 1:2 per held card x 4 gets, 2:1 for brick x 4, 1+1:1 brick+lumber x 3 gets
    assert len(shapes) == 2 * 4 * 2 + 4 + 3


def _view(**kw):
    base = dict(phase='actions', seat=0, actions=({'type': 'end_turn'},),
                players=tuple(SimpleNamespace(resources={B: 1, L: 2, W: 0, G: 0, O: 0}) for _ in range(4)))
    base.update(kw)
    return SimpleNamespace(**base)


def test_offer_legal_mirrors_the_engine_checks():
    ok = {'type': 'offer_trade', 'recipient': 2, 'give': {'lumber': 2}, 'receive': {'ore': 1}}
    assert ct.offer_legal(_view(), 0, ok)
    bad = [dict(ok, recipient=0), dict(ok, recipient=4), dict(ok, give={'lumber': 3}), dict(ok, give={}),
           dict(ok, receive={'lumber': 1}), dict(ok, receive={'gold': 1}), dict(ok, receive={'ore': 0}),
           {**ok, 'extra': 1}, dict(ok, type='bank_trade')]
    assert not any(ct.offer_legal(_view(), 0, o) for o in bad)
    assert not ct.offer_legal(_view(phase='roll'), 0, ok)
    assert not ct.offer_legal(_view(actions=({'type': 'build_road', 'edge': [0, 1]},)), 0, ok)
    assert not ct.offer_legal(_view(seat=1), 0, ok)


# ------------------------------------------------------------------------------------------------ conditioning
def test_condition_hand_keeps_the_public_size_and_covers_the_bundle():
    est = {r: 0.6 for r in Resource}                      # a three-card OpenHex hand: 0.6 per type
    cond = ct.condition_hand(est, 3, {O: 1})
    assert sum(cond.values()) == pytest.approx(3) and cond[O] >= 1
    assert all(v >= 0 for v in cond.values())
    multi = ct.condition_hand(est, 3, {O: 2})
    assert sum(multi.values()) == pytest.approx(3) and multi[O] >= 2
    assert ct.condition_hand(est, 1, {O: 2}) is None      # impossible for a one-card hand
    covered = {B: 2.0, L: 0.0, W: 1.0, G: 0.0, O: 1.0}
    assert ct.condition_hand(covered, 4, {B: 1}) == pytest.approx(covered)   # unchanged when already covered
    assert sum(ct.condition_hand({r: 0.0 for r in Resource}, 2, {O: 1}).values()) == pytest.approx(2)


class _Recorder:
    """A critic stand-in: records every encoded world's per-seat card totals, returns logit 0."""

    def __init__(self, monkeypatch):
        self.rows = []
        monkeypatch.setattr(ct, 'encode_world', self.encode)

    def encode(self, game, seat):
        self.rows.append([sum(p.resources.values()) for p in game.players])
        return len(self.rows) - 1


def _bare_planner(world, **flags):
    pl = type('Bare', (ct.CriticTradePlanner,), flags).__new__(type('Bare', (ct.CriticTradePlanner,), flags))
    pl._logits = lambda rows: [0.0] * len(rows)
    pl._world = lambda view: world
    pl._ct_partners = {}
    return pl


def _fractional_world():
    game = Game.new([f'p{s}' for s in range(4)], 3)
    game.players[0].resources = {B: 2, L: 1, W: 1, G: 0, O: 0}
    for s in (1, 2, 3):
        game.players[s].resources = {r: 0.6 for r in Resource}   # card-counted three-card hands
    view = SimpleNamespace(players=tuple(SimpleNamespace(resource_count=c) for c in (4, 3, 3, 1)))
    return game, view


@pytest.mark.parametrize('give,get', [({B: 1}, {O: 1}), ({B: 1}, {O: 2}), ({B: 1, L: 1}, {G: 1}), ({B: 2}, {W: 1})])
def test_trade_gains_conserve_cards_for_fractional_estimates(monkeypatch, give, get):
    """Codex HOLD @421c4ab: the baseline is the conditioned hand at the public size and the trade moves exactly the
    bundles; a bundle larger than the public hand is skipped."""
    game, view = _fractional_world()
    rec = _Recorder(monkeypatch)
    pl = _bare_planner(game)
    gains = pl.trade_gains(game, view, [(0, 1, give, get), (0, 3, give, get)])
    sent, got = sum(give.values()), sum(get.values())
    if got > 1:
        assert gains[1] is None                            # seat 3 shows one card: impossible
    base_me, base_other, after_me, after_other = rec.rows[:4]
    assert base_me == base_other and after_me == after_other
    assert base_me[1] == pytest.approx(3) and base_me[0] == 4
    assert after_me[1] == pytest.approx(3 - got + sent) and after_me[0] == 4 - sent + got
    assert [round(t, 9) for t in after_me[2:]] == [round(t, 9) for t in base_me[2:]]
    assert game.players[1].resources == {r: 0.6 for r in Resource}   # the world is restored
    assert game.players[0].resources == {B: 2, L: 1, W: 1, G: 0, O: 0}


@pytest.mark.parametrize('offer', [
    {'owner': 1, 'recipient': 0, 'give': {'ore': 2}, 'receive': {'brick': 1}},    # proposer pays two
    {'owner': 1, 'recipient': 0, 'give': {'ore': 1}, 'receive': {'brick': 1, 'lumber': 1}},   # we pay two
])
def test_answer_gains_condition_on_the_public_offer_and_conserve_cards(monkeypatch, offer):
    game, view = _fractional_world()
    rec = _Recorder(monkeypatch)
    pl = _bare_planner(game, A2=True)
    view = SimpleNamespace(players=view.players, trade_offer=offer)
    pl.answer_gains(view, 0)
    base, _, after, _ = rec.rows
    paid, received = sum(offer['give'].values()), sum(offer['receive'].values())
    assert base[1] == pytest.approx(3) and after[1] == pytest.approx(3 - paid + received)
    assert after[0] == 4 + paid - received
    impossible = SimpleNamespace(players=(view.players[0], SimpleNamespace(resource_count=1)) + view.players[2:],
                                 trade_offer=offer)
    if paid > 1:
        assert pl.answer_gains(impossible, 0) == (-1.0, 0.0)


# ------------------------------------------------------------------------------------------------ confirmation gate
def test_driver_cancels_when_only_an_excluded_seat_accepts(tmp_path):
    """Codex HOLD @421c4ab: the preferred recipient rejects and only a seat outside ``partners`` (an excluded leader)
    accepts -> the offer is cancelled; an accepting partner is confirmed; without ``partners`` the default holds."""
    import test_openhex_bridge as tb
    from tools.openhex.client import SeatDriver
    gated = dict(tb.OFFER, partners=['white', 'orange'])
    cases = [
        (gated, lambda i: (['blue'], ['white']), {'type': 'cancelTrade', 'tradeId': 7}),
        (gated, lambda i: (['blue', 'orange'], ['white']), {'type': 'confirmTrade', 'tradeId': 7, 'partner': 'orange'}),
        (gated, lambda i: (['white', 'blue'], []), {'type': 'confirmTrade', 'tradeId': 7, 'partner': 'white'}),
        (tb.OFFER, lambda i: (['blue'], ['white']), {'type': 'confirmTrade', 'tradeId': 7, 'partner': 'blue'}),
    ]
    for i, (reply, scenario, follow) in enumerate(cases):
        client = tb._FakeClient(scenario)
        driver = SeatDriver(client, tb._StubBridge([reply]), 'g', record_dir=tmp_path / str(i), poll=0.5, offer_wait=5.0)
        assert driver.step() == 'acted'
        assert client.submitted[1:] == [follow], (i, client.submitted)
        assert driver.stats.get('offers_gated', 0) == (1 if i == 0 else 0)


def test_bridge_passes_partners_only_for_policies_that_gate():
    from tools.openhex.decide import Bridge
    colors = ['red', 'blue', 'white', 'orange']
    ctx = {'board_map': SimpleNamespace(engine_to_vertex={}, engine_to_edge={}), 'decision': 'actions',
           'seats': SimpleNamespace(color=lambda s: colors[s])}
    offer = {'type': 'offer_trade', 'recipient': 2, 'give': {'brick': 1}, 'receive': {'ore': 1}}
    gate = SimpleNamespace(offer_partners=lambda a: [2, 3])
    out = Bridge._translate(None, offer, None, gate, 0, ctx)
    assert out['recipient'] == 'white' and out['partners'] == ['white', 'orange']
    for policy in (SimpleNamespace(), SimpleNamespace(offer_partners=lambda a: None)):
        assert 'partners' not in Bridge._translate(None, offer, None, policy, 0, ctx)


def test_offer_partners_only_for_p_offers():
    game, _ = _fractional_world()
    offer = {'type': 'offer_trade', 'recipient': 1, 'give': {'brick': 1}, 'receive': {'ore': 1}}
    p = _bare_planner(game, P=True)
    p._ct_partners = {ct._offer_key(offer): [1, 2]}
    assert p.offer_partners(offer) == [1, 2]
    assert p.offer_partners(dict(offer, give={'lumber': 1})) is None
    assert _bare_planner(game, A2=True).offer_partners(offer) is None


# ------------------------------------------------------------------------------------------------ A2 unit fixture
ACCEPT = {'type': 'accept_trade'}
REJECT = {'type': 'reject_trade'}


def _offer_view(actions=(ACCEPT, REJECT)):
    return SimpleNamespace(phase='trade_response', seat=1, actions=tuple(actions),
                           trade_offer={'owner': 0, 'recipient': 1, 'give': {'ore': 1}, 'receive': {'wool': 1}})


@needs_model
@pytest.mark.parametrize('mine,theirs,accept', [
    (0.02, 0.01, True), (0.02, 0.02, True), (0.01, 0.02, False), (0.0, -0.01, False), (-0.01, -0.05, False),
    (0.03, -0.01, True)])
def test_a2_accepts_only_when_the_critic_condition_holds(monkeypatch, mine, theirs, accept):
    pol = ct.make('A2', random.Random(1))
    monkeypatch.setattr(pol, 'answer_gains', lambda view, seat: (mine, theirs))
    assert pol.choose(_offer_view(), 1) == (ACCEPT if accept else REJECT)
    # without a legal accept it never accepts
    assert pol.choose(_offer_view((REJECT,)), 1) == REJECT


@needs_model
def test_a1_rejects_every_offer(monkeypatch):
    pol = ct.make('A1', random.Random(1))
    monkeypatch.setattr(pol, 'answer_gains', lambda view, seat: (1.0, -1.0))
    assert pol.choose(_offer_view(), 1) == REJECT


# ------------------------------------------------------------------------------------------------ games
@needs_model
def test_every_proposal_and_answer_is_legal_and_a1_never_accepts():
    """Seeded games with P+A2 at seat 0 and A1 at seat 2 among production: every offer passes ``offer_legal`` and
    the engine's own check (``Game.apply``), every answer is in the legal set, A1 never accepts, A2 accepts only on
    the critic condition."""
    seen = {'offers': 0, 'a2_answers': 0, 'a2_accepts': 0, 'a1_answers': 0}
    for seed in (101, 102, 103):
        pol = [ct.make('P+A2', random.Random(seed)), prod(seed * 17 + 2), ct.make('A1', random.Random(seed + 7)),
               prod(seed * 17 + 4)]

        def check(game, seat, view, action, pol=pol):
            if seat in (0, 2) and action['type'] == 'offer_trade':
                assert ct.offer_legal(view, seat, action), action   # seat 2 (A1) proposes with production's T
                seen['offers'] += seat == 0
                if seat == 0:
                    partners = pol[0].offer_partners(action)
                    assert action['recipient'] in partners
                    give = {Resource(r): n for r, n in action['give'].items()}
                    get = {Resource(r): n for r, n in action['receive'].items()}
                    world = pol[0]._world(view)
                    for p in partners:
                        assert view.players[p].public_points < ct.LEADER_POINTS
                        mine, theirs = pol[0].trade_gains(world, view, [(0, p, give, get)])[0]
                        assert mine > 0 and theirs >= 0
                else:
                    assert pol[2].offer_partners(action) is None   # T offers keep the client's default
            if seat in (0, 2) and view.phase == 'trade_response':
                assert action in view.actions and action['type'] in ('accept_trade', 'reject_trade')
                if seat == 2:
                    seen['a1_answers'] += 1
                    assert action['type'] == 'reject_trade'
                else:
                    seen['a2_answers'] += 1
                    mine, theirs = pol[0].answer_gains(view, seat)
                    if action['type'] == 'accept_trade':
                        seen['a2_accepts'] += 1
                        assert mine > 0 and mine >= theirs
                    elif any(a['type'] == 'accept_trade' for a in view.actions):
                        assert not (mine > 0 and mine >= theirs)
            if seat in (0, 2) and action['type'] not in ('offer_trade',):
                assert action in view.legal_actions(seat)
        play(pol, seed, on_decision=check)
        assert pol[0].critic_stats['illegal_suppressed'] == 0
    assert seen['offers'] > 0 and seen['a2_answers'] > 0 and seen['a1_answers'] > 0, seen


@needs_model
def test_at_most_two_proposals_per_decision_point_and_no_repeat_in_a_turn():
    pol = [ct.make('P', random.Random(5))] + [prod(5 * 17 + s + 1) for s in range(1, 4)]
    points, turns = {}, {}

    def check(game, seat, view, action):
        if seat == 0 and action['type'] == 'offer_trade':
            key = pol[0]._decision_point(view, 0)
            points[key] = points.get(key, 0) + 1
            turns.setdefault(view.turn, []).append(json.dumps([action['give'], action['receive']], sort_keys=True))
    play(pol, 5, on_decision=check)
    assert points and max(points.values()) <= ct.PROPOSALS_PER_POINT
    assert all(len(v) == len(set(v)) for v in turns.values())
    assert pol[0].stats['oh_offers'] == 0   # P replaces T's offers


@needs_model
@pytest.mark.parametrize('seed', [11, 12])
def test_all_switches_off_is_production_action_for_action(seed):
    a = [prod(seed * 17 + s + 1) for s in range(4)]
    b = [ct.make('', random.Random(seed * 17 + 1))] + [prod(seed * 17 + s + 1) for s in range(1, 4)]
    g1, t1 = play(a, seed)
    g2, t2 = play(b, seed)
    assert t1 == t2 and g1.winner == g2.winner
    assert b[0].critic_stats == {k: 0 for k in b[0].critic_stats}


def _scramble(game, seat, rng):
    """The same public position with the other seats' resource cards redealt among them at equal hand sizes and
    equal resource totals (so the bank and every public count is unchanged)."""
    other = deepcopy(game)
    seats = [s for s in range(4) if s != seat]
    pool = [r for s in seats for r, n in other.players[s].resources.items() for _ in range(n)]
    rng.shuffle(pool)
    for s in seats:
        n = sum(other.players[s].resources.values())
        hand = {r: 0 for r in Resource}
        for r in pool[:n]:
            hand[r] += 1
        pool = pool[n:]
        other.players[s].resources = hand
    return other


@needs_model
def test_proposals_and_answers_read_public_information_and_our_hand_only():
    """Redealing opponents' hidden hands at equal counts gives the same ranked proposals and the same answer gains."""
    rng = random.Random(9)
    checked = changed = 0
    pol = [prod(77 * 17 + s + 1) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], 77)
    while game.winner is None and checked < 25:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        if view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions):
            hidden = _scramble(game, seat, rng)
            changed += any(hidden.players[s].resources != game.players[s].resources for s in range(4) if s != seat)
            v2 = Observation.for_policy(hidden, seat, pol[seat])
            a = ct.make('P', random.Random(3)).ranked_critic_offers(view, seat)
            b = ct.make('P', random.Random(3)).ranked_critic_offers(v2, seat)
            assert a == b
            checked += 1
        game.apply(seat, pol[seat].choose(view, seat))
    assert checked >= 20 and changed > 0


# ------------------------------------------------------------------------------------------------ declarations
def test_declarations_fields_arms_gates_and_power():
    from tools.openhex import arena
    want = {'p': (['p'], .04, .052, []), 'a2': (['a2', 'a1'], .02, .032, ['a1']), 'pa2': (['pa2'], .04, .052, [])}
    arm_policy = {'p': 'ctp', 'a2': 'cta2', 'a1': 'cta1', 'pa2': 'ctp_a2'}
    seeds = []
    for key, path in DECLS.items():
        config, _ = arena.load_config(path)
        arms, bar, alt, reported = want[key]
        assert config['role'] == arena.DEV_ROLE and config['artifacts'] == {} and config['status'] in ('predeclared', 'ready')
        assert config['seeds'][1] == 1024 and config['multiplicity'] == 3
        assert config['analysis'] == {'alpha': .05 / 3, 'variance_floor': .25}
        assert sorted(config['family']['siblings']) == sorted(p.stem for p in DECLS.values())
        seeds.append(config['seeds'])
        opp = {'prod': f'ours:{PROD}', 'crl': 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'}
        expect = {}
        for f, o in opp.items():
            for a in arms:
                expect[f'{f}-{a}'] = (f'ours:{PROD}_{arm_policy[a]}', [o] * 3)
            expect[f'{f}-ctl'] = (f'ours:{PROD}', [o] * 3)
        assert {m['name']: (m['candidate'], m['opponents']) for m in config['matchups']} == expect
        assert {(g['field'], g['candidate'], g['control']) for g in config['gates']} == {
            ('F-prod', f'prod-{arms[0]}', 'prod-ctl'), ('F-crl', f'crl-{arms[0]}', 'crl-ctl')}
        for g in config['gates']:
            assert (g['min_point'], g['min_lcb'], g['max_rejected'], g['max_p95_ms']) == (bar, 0.0, 0, 2000)
            assert (g['alternative'], g['planning_sigma']) == (alt, .27) and g['alternative'] > g['min_point']
        assert {(r['candidate'], r['control']) for r in config['reported']} == {
            (f'{f}-{a}', f'{f}-ctl') for f in opp for a in reported}
        power = arena.check_power(config)
        block = config['power']
        assert block['alternative_effect'] == alt and block['planning_sigma'] == .27 and block['power'] == .8
        assert power['joint'] == block['joint_pass_probability_at_alternative'] >= .8
        assert block['joint_pass_probability_at_bar'] == pytest.approx(.25, abs=1e-3)
        need = block['required_seeds_for_0.8']
        assert arena.check_power(dict(config, seeds=[config['seeds'][0], need]))['joint'] >= .8
        with pytest.raises(arena.AdmissionRefused, match='underpowered'):
            arena.check_power(dict(config, seeds=[config['seeds'][0], need - 1]))
    spans = sorted((s, s + n - 1) for s, n in seeds)
    assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))


CONFIRM = ROOT / 'experiments' / 'openhex-critic-a2-confirm.json'


def test_a2_confirmation_is_powered_jointly_on_a_fresh_block():
    from tools.openhex import arena
    config, _ = arena.load_config(CONFIRM)
    assert config['role'] == arena.DEV_ROLE and config['status'] in ('predeclared', 'ready') and config['artifacts'] == {}
    assert config['multiplicity'] == 1 and config['analysis'] == {'alpha': .05, 'variance_floor': .25}
    opp = {'prod': f'ours:{PROD}', 'crl': 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'}
    assert {m['name']: (m['candidate'], m['opponents']) for m in config['matchups']} == {
        **{f'{f}-a2': (f'ours:{PROD}_cta2', [o] * 3) for f, o in opp.items()},
        **{f'{f}-ctl': (f'ours:{PROD}', [o] * 3) for f, o in opp.items()}}
    assert {(g['field'], g['candidate'], g['control']) for g in config['gates']} == {
        ('F-prod', 'prod-a2', 'prod-ctl'), ('F-crl', 'crl-a2', 'crl-ctl')}
    for g in config['gates']:
        assert (g['min_point'], g['min_lcb'], g['max_rejected'], g['max_p95_ms']) == (.005, 0.0, 0, 2000)
        assert (g['alternative'], g['planning_sigma']) == (.015, .25)
    assert config['seeds'][1] % 256 == 0
    power = arena.check_power(config)
    block = config['power']
    assert power['joint'] == block['joint_pass_probability_at_alternative'] >= .8 == block['power']
    need = block['required_seeds_for_0.8']
    assert need <= config['seeds'][1] < need + 256
    assert arena.check_power(dict(config, seeds=[config['seeds'][0], need]))['joint'] >= .8
    with pytest.raises(arena.AdmissionRefused, match='underpowered'):
        arena.check_power(dict(config, seeds=[config['seeds'][0], need - 1]))
    lo, hi = config['seeds'][0], sum(config['seeds']) - 1
    for path in DECLS.values():
        s, n = json.loads(path.read_text())['seeds']
        assert hi < s or lo > s + n - 1


@pytest.mark.parametrize('key', [*sorted(DECLS), 'confirm'])
def test_a_predeclared_copy_is_refused_before_any_game(tmp_path, key):
    from scripts import openhex_arena as cli
    data = json.loads({**DECLS, 'confirm': CONFIRM}[key].read_text())
    data['status'] = 'predeclared'
    copy = tmp_path / 'decl.json'
    copy.write_text(json.dumps(data))
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


def test_admission_refuses_an_unknown_catanrl_variant(monkeypatch):
    from tools.openhex import arena
    monkeypatch.setenv(arena.STRICT_ENV, '0')
    config, _ = arena.load_config(DECLS['p'])
    bad = 'plugin:tools.openhex.catanrl:make:not-a-variant'
    config = dict(config, matchups=[dict(m, candidate=bad, opponents=[bad] * 3) for m in config['matchups']])
    monkeypatch.setattr(arena, '_pin_economic_binding', lambda: {'model_hash': None})
    with pytest.raises(arena.AdmissionRefused, match='unknown catanrl variant'):
        arena.admit(config)
