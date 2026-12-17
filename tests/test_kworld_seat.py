"""K-world planning on Release 19 (``scripts/kworld.py``; seats ``value_swap_seat.make_r19_kw*_seat``;
experiments/r19-kworld-gs-dev.json).

* routing: one factory per arm, each a ``FACTORY_BASES`` key the arena recognizes (tiles qualification and
  attestation), composed on the Release 19 base, refusing a v2 stem and an unknown arm;
* sampling: integral estimates are a point mass; every dealt hand keeps its public count, the certain cards
  (``floor``), the offered cards of a trade proposer and the bank's supply; the residual draw is unbiased;
* K=1 at beam 4x5 is Release 19 move for move on seeded native games; K=4 is deterministic and differs;
* no hidden information: with the deck, every opponent's hand and development cards redealt (same public history),
  the sampled worlds, the plan choice, the TO offers and the trade answers are identical, for K=4 and K=16;
* in the local OpenHex arena a K=4 seat is healthy and counts strictly."""
import copy
import functools
import json
import math
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import kworld as kw  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
T16V3 = 'checkpoints/value-t16v3'
R19 = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
R19_SPEC = f'{cli.SWAP_MODULE}make_r16_vp_to_v3_seat:{T16V3}'
KW4_SPEC = f'{cli.SWAP_MODULE}make_r19_kw4_seat:{T16V3}'
SEED = 173
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_every_arm_is_a_recognized_value_swap_seat(monkeypatch):
    assert R19 == seat.R19_BASE
    want = {f'make_r19_kw{k}{"" if w == 4 else f"_b{w}"}_seat': f'{R19}@kw{k}b{w}x5' for k in (1, 2, 4, 8, 16) for w in (4, 8)}
    assert seat.KWORLD_FACTORIES == want and all(seat.FACTORY_BASES[n] == b for n, b in want.items())
    calls = []
    monkeypatch.setattr(seat, 'make_r15_seat', lambda **kw: calls.append(kw) or 'seat')
    for name, base in want.items():
        spec = f'{cli.SWAP_MODULE}{name}:{T16V3}'
        assert cli._swap_seat(spec) == (T16V3, base)
        calls.clear()
        assert getattr(seat, name)(client=1, color='red', seed=9, arg=T16V3) == 'seat'
        assert calls == [dict(client=1, color='red', seed=9, arg=T16V3, counting=True, base=base)]
        with pytest.raises(ValueError, match='encoder-v3 export only'):
            getattr(seat, name)(client=1, color='red', seed=9, arg=T15C)
    with pytest.raises(cli.AdmissionRefused):
        cli._swap_seat(f'{cli.SWAP_MODULE}make_r19_kw3_seat:{T16V3}')
    with pytest.raises(ValueError, match='Release 19 base only'):
        seat._base(f'{seat.R14_BASE}@kw4b4x5', random.Random(0))
    config = {'matchups': [{'candidate': KW4_SPEC, 'opponents': [R19_SPEC] * 3}]}
    assert cli._swap_seats(config) == sorted([KW4_SPEC, R19_SPEC])


def test_parse_and_label_round_trip():
    assert kw.parse('kw4b8x5') == {'k': 4, 'width': 8, 'depth': 5, 'pen': 0.0}
    assert kw.parse('kw16b4x5p0.5') == {'k': 16, 'width': 4, 'depth': 5, 'pen': 0.5}
    for spec in ('kw4b8x5', 'kw16b4x5p0.5', 'kw1b4x5'):
        assert kw.label(kw.parse(spec)) == spec
    for bad in ('kw0b4x5', 'kw4b4', 'k4b4x5', 'kw65b4x5'):
        with pytest.raises(ValueError):
            kw.parse(bad)


def _res():
    from catan_ai.engine import RESOURCES
    return RESOURCES


def test_integral_estimates_are_dealt_exactly():
    R = _res()
    est = {R[0]: 2.0, R[1]: 0.0, R[2]: 1.0, R[3]: 0.0, R[4]: 3.0}
    for s in range(20):
        supply = {r: 19 for r in R}
        assert kw.sample_hand(random.Random(s), est, 6, supply) == {r: int(est[r]) for r in R}
        assert supply == {r: 19 - int(est[r]) for r in R}


def test_dependent_rounding_preserves_the_estimate_marginals():
    """Codex HOLD #537 (4): weighted draws without replacement biased the residuals ((.9, .9, .2) -> (.866, .864,
    .271)); dependent rounding keeps every marginal and deals each resource its floor or ceiling."""
    R = _res()
    for est, total in (({R[0]: .9, R[1]: .9, R[2]: .2}, 2), ({R[0]: 1.6, R[1]: 0.4, R[2]: 1.0, R[3]: .5, R[4]: .5}, 4)):
        rng, n = random.Random(1), 20000
        sums = dict.fromkeys(R, 0)
        for _ in range(n):
            hand = kw.sample_hand(rng, est, total, {r: 19 for r in R})
            assert sum(hand.values()) == total
            for r in R:
                e = est.get(r, 0.0)
                assert math.floor(e) <= hand[r] <= math.ceil(e), (r, e, hand[r])
                sums[r] += hand[r]
        for r in R:
            assert abs(sums[r] / n - est.get(r, 0.0)) < 0.012, (r, sums[r] / n, est.get(r, 0.0))


def test_public_cards_are_dealt_before_any_floor():
    """Codex HOLD #537 (1): an earlier floor consumed the slot of a mandatory offered card."""
    R = {r.value: r for r in _res()}
    for seed in range(200):
        supply = {r: 19 for r in R.values()}
        supply[R['ore']] -= 2   # reserved by the caller
        hand = kw.sample_hand(random.Random(seed), {R['brick']: 1.5, R['lumber']: 0.5}, 2, supply, {R['ore']: 2})
        assert hand[R['ore']] == 2 and sum(hand.values()) == 2


def test_a_high_offset_keeps_every_card():
    """Codex HOLD #537 @b3d956b6 (2): an offset of 1 - 5e-10 lost a card at the terminal boundary."""
    R = _res()

    class High(random.Random):
        def random(self):
            return 1 - 5e-10
    for est, total in (({R[0]: 1.5, R[1]: .5}, 2), ({R[0]: .9, R[1]: .9, R[2]: .2}, 2), ({R[4]: 3.0}, 3)):
        hand = kw.sample_hand(High(3), est, total, {r: 19 for r in R})
        assert sum(hand.values()) == total and all(math.floor(est.get(r, 0)) <= hand[r] <= math.ceil(est.get(r, 0))
                                                   for r in R)


def test_a_saturated_bank_keeps_every_certain_card_in_any_seat_order():
    """Codex HOLD #537 @b3d956b6 (1): hands dealt one seat after another from a shared bank let an earlier seat's
    fractional draw take a later seat's certain card (ore [7, 7, 5]). Dealt jointly, every seat keeps its floors, the
    bank holds, the counts are exact and the marginals equal the estimates, whatever the seat order."""
    import itertools
    R = {r.value: r for r in _res()}
    z = dict.fromkeys(R.values(), 0.0)
    rows = [({**z, R['ore']: 6.5, R['brick']: .5}, 7), ({**z, R['ore']: 6.5, R['brick']: .5}, 7), ({**z, R['ore']: 6.0}, 6)]
    # through sample_worlds (our seat holds no ore), opponents in every order
    for order in itertools.permutations(range(3)):
        hands = [{**z, R['grain']: 1.0}] + [rows[i][0] for i in order]
        world = _stub_world(hands, [0] * 4)
        view = _stub_view(world, 0, [1] + [rows[i][1] for i in order], [0] * 4)
        for salt in range(100):
            for _, w in kw.sample_worlds(world, view, 0, 4, f'{order}{salt}', merge=False):
                for s, i in enumerate(order, start=1):
                    assert w.players[s].resources[R['ore']] >= math.floor(rows[i][0][R['ore']])
                    assert sum(w.players[s].resources.values()) == rows[i][1]
    # deal_hands directly: marginals
    for order in itertools.permutations(range(3)):
        est, tot = [rows[i][0] for i in order], [rows[i][1] for i in order]
        sums, n = [[0, 0] for _ in order], 3000
        rng = random.Random(1)
        for _ in range(n):
            supply = {r: 19 for r in R.values()}
            hands = kw.deal_hands(rng, est, tot, supply)
            assert supply == {r: 19 for r in R.values()}
            assert [sum(h.values()) for h in hands] == tot
            assert sum(h[R['ore']] for h in hands) <= 19
            for h, e, acc in zip(hands, est, sums):
                assert math.floor(e[R['ore']]) <= h[R['ore']] <= math.ceil(e[R['ore']])
                acc[0] += h[R['ore']]
                acc[1] += h[R['brick']]
        for e, acc in zip(est, sums):
            assert abs(acc[0] / n - e[R['ore']]) < 0.03 and abs(acc[1] / n - e[R['brick']]) < 0.03, (order, acc, e)


@pytest.mark.parametrize('brick', [[6.365688916912585, 6.057998924774707, 6.5763121583127075],   # sums to 19
                                   [7.271423, 5.455954, 6.466889]])                           # overfull: fitted first
def test_a_saturated_column_is_balanced_before_rounding(brick):
    """Codex HOLD #537 @5cbc28ec: rational conversion row by row left the bank slack of a saturated column slightly
    negative and sample_worlds raised. The balanced matrix keeps counts, the bank and the marginals."""
    R = {r.value: r for r in _res()}
    z = dict.fromkeys(R.values(), 0.0)
    hands = [dict(z)] + [{**z, R['brick']: x, R['lumber']: 8 - x} for x in brick]
    world = _stub_world(hands, [0] * 4)
    view = _stub_view(world, 0, [0, 8, 8, 8], [0] * 4)
    fitted = [x * 19 / sum(brick) for x in brick] if sum(brick) > 19 else brick
    sums, n = [0.0, 0.0, 0.0], 0
    for salt in range(400):
        for _, w in kw.sample_worlds(world, view, 0, 8, f"sat{salt}", merge=False):
            assert [sum(p.resources.values()) for p in w.players] == [0, 8, 8, 8]
            assert sum(p.resources[R['brick']] for p in w.players) <= 19
            for s in (1, 2, 3):
                b = w.players[s].resources[R['brick']]
                assert math.floor(fitted[s - 1] - 1e-9) <= b <= math.ceil(fitted[s - 1] + 1e-9)
                sums[s - 1] += b
            n += 1
    for s in range(3):
        assert abs(sums[s] / n - fitted[s]) < 0.05, (s, sums[s] / n, fitted[s])


def _stub_view(world, seat, counts, devs, phase='actions', offer=None):
    from types import SimpleNamespace
    players = [SimpleNamespace(resource_count=c, development_count=d, development=[] if i == seat else None)
               for i, (c, d) in enumerate(zip(counts, devs))]
    return SimpleNamespace(turn=30, phase=phase, events=(), players=players, trade_offer=offer, seat=seat)


def _stub_world(hands, devs):
    from catan_ai.engine import Game
    g = Game.new(list('abcd'), 7)
    for p, h, d in zip(g.players, hands, devs):
        p.resources = dict(h)
        p.development = [('knight', -1)] * d
    return g


def test_every_sampled_offer_is_feasible_with_a_tight_bank():
    """Codex HOLD #537 (1): an earlier seat consumed the bank's last cards the proposer is publicly holding; every
    world must let the proposer pay its offer (and keep counts and the bank)."""
    R = {r.value: r for r in _res()}
    z = dict.fromkeys(R.values(), 0.0)
    hands = [dict(z, ore=0) for _ in range(4)]
    hands[0] = {**z, R['ore']: 15.0, R['grain']: 1.0}   # our exact hand: 4 ore left in the bank
    hands[1] = {**z, R['ore']: 2.5, R['brick']: 0.5}    # an estimate that would take the bank's ore first
    hands[2] = {**z, R['wool']: 1.0}
    hands[3] = {**z, R['ore']: 1.2, R['lumber']: 0.8}     # the proposer, publicly offering 2 ore
    world = _stub_world(hands, [0, 0, 0, 0])
    offer = {'owner': 3, 'give': {'ore': 2}, 'receive': {'grain': 1}}
    view = _stub_view(world, 0, [16, 3, 1, 2], [0, 0, 0, 0], 'trade_response', offer)
    for seed in range(300):
        for _, w in kw.sample_worlds(world, view, 0, 8, f'salt{seed}'):
            assert w.players[3].resources[R['ore']] >= 2
            assert [sum(p.resources.values()) for p in w.players] == [16, 3, 1, 2]
            assert all(sum(p.resources[r] for p in w.players) <= 19 for r in R.values())


def test_merged_worlds_weigh_as_the_unmerged_samples():
    """Codex HOLD #537 (2): worlds merged on hands alone gave the first deal's development cards the group's weight.
    The merged set must carry exactly the weight of each (hands, development cards) the K unmerged samples hold."""
    from collections import Counter
    from catan_ai.engine import RESOURCES
    R = {r.value: r for r in _res()}
    z = dict.fromkeys(R.values(), 0.0)
    hands = [{**z, R['ore']: 2.0}, {**z, R['brick']: 0.5, R['lumber']: 0.5}, {**z, R['wool']: 2.0}, {**z, R['ore']: 1.0}]
    world = _stub_world(hands, [0, 2, 1, 2])
    view = _stub_view(world, 0, [2, 1, 2, 1], [0, 2, 1, 2])

    def key(w):
        return tuple((tuple(p.resources[r] for r in RESOURCES), tuple(sorted(p.development))) for p in w.players[1:])
    for k in (4, 16):
        merged, oracle = Counter(), Counter()
        for weight, w in kw.sample_worlds(world, view, 0, k, 'salt', merge=True):
            merged[key(w)] += weight
        for weight, w in kw.sample_worlds(world, view, 0, k, 'salt', merge=False):
            oracle[key(w)] += weight
            assert weight == 1 / k
        assert merged == oracle and abs(sum(merged.values()) - 1) < 1e-12
        if k == 16:   # hands repeat while the cards differ
            assert len({tuple(part[0] for part in key) for key in oracle}) < len(oracle)


def test_the_world_cache_is_held_by_the_view_itself(monkeypatch):
    """Codex HOLD #537 (3): the cache keyed by id(view) handed a later view at the same coordinates (a reused id) the
    first view's worlds. Every id collides here (as a freed view's reused id does), so only identity can tell the views
    apart."""
    monkeypatch.setattr(kw, 'id', lambda _obj: 0, raising=False)
    R = {r.value: r for r in _res()}
    z = dict.fromkeys(R.values(), 0.0)

    class Stub(kw.KWorldMixin):
        KW = {'k': 4}
        kw_salt = 'salt'

        def _world(self, view):
            return view.world.clone()
    bot = Stub()

    class View:
        pass

    def fill(v, world):
        for name, value in vars(_stub_view(world, 0, [1, 1, 0, 0], [0] * 4)).items():
            setattr(v, name, value)
        v.world = world
        return v
    frac = _stub_world([{**z, R['ore']: 1.0}, {**z, R['brick']: .5, R['lumber']: .5}, {**z}, {**z}], [0] * 4)
    exact = _stub_world([{**z, R['ore']: 1.0}, {**z, R['brick']: 1.0}, {**z}, {**z}], [0] * 4)
    for _ in range(50):
        a = fill(View(), frac)
        got = bot._kw_worlds(a, 0)[1]
        assert got is not None
        del a, got
        b = View()
        fill(b, exact)
        got = bot._kw_worlds(b, 0)[1]
        assert got is None               # b's own (integral) world, never the previous view's samples
        assert bot._kw_cache[0] is b
        del b, got


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t16v3'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def _bot(name, rng):
    return seat.make_planner(T16V3, rng, 'float64', seat.FACTORY_BASES[name] if name else R19)


def _play(name, s=SEED, others=None):
    """Seat 0 plays ``name`` (None: Release 19), seats 1-3 Release 19 (``others``: the same as seat 0)."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], s)
    bots = [_bot(name if i == 0 or others == 'same' else None, random.Random(s * 17 + i + 1)) for i in range(4)]
    trace, states = [], []
    while game.winner is None and game.turn < 1000:
        p = game.current
        if p == 0:
            states.append((copy.deepcopy(game), p))
        action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
        trace.append((p, action))
        game.apply(p, action)
    return trace, (game.winner, game.turn), bots, states


@functools.lru_cache(maxsize=4)
def _game(name, s=SEED):
    return _play(name, s)


@pytest.mark.parametrize('s', [SEED, 911])
def test_k1_is_release_19_move_for_move(s):
    _local_weights()
    want, want_end, _, _ = _game(None, s)
    got, end, bots, _ = _play('make_r19_kw1_seat', s, others='same')
    control, control_end, _, _ = _play(None, s, others='same')
    assert (got, end) == (control, control_end)
    from catan_ai.hybrid_serving import PICKER
    assert bots[0].cfg == PICKER and (PICKER['width'], PICKER['depth']) == kw.BEAM
    assert bots[0].admission_identity()['kworld'] == 'kworld-v4: K=1 beam=4x5 agg=mean-0.0sd'
    assert bots[0].kw_stats['plan_sampled'] == bots[0].kw_stats['offer_sampled'] == 0
    assert _game('make_r19_kw1_seat', s)[:2] == (want, want_end)


def test_k4_is_deterministic_samples_and_differs():
    _local_weights()
    first, end, bots, _ = _game('make_r19_kw4_seat')
    again, end2, _, _ = _play('make_r19_kw4_seat')
    assert (again, end2) == (first, end)
    stats = bots[0].kw_stats
    assert stats['plan_sampled'] > 0 and stats['offer_sampled'] > 0 and stats['worlds_distinct'] > stats['plan_sampled']
    assert bots[0].cfg['width'] == 4 and bots[0].admission_identity()['kworld'].startswith('kworld-v4: K=4 beam=4x5')
    assert first != _game(None)[0]
    wide = _bot('make_r19_kw4_b8_seat', random.Random(1))
    assert (wide.cfg['width'], wide.cfg['depth']) == (8, 5)


def _redeal(game, s, rng):
    """Hidden information redealt: deck order, every opponent's hand and development cards (same counts)."""
    from catan_ai.engine import Resource
    g = copy.deepcopy(game)
    rng.shuffle(g.deck)
    for o, p in enumerate(g.players):
        if o == s:
            continue
        total = sum(p.resources.values())
        hand = dict.fromkeys(Resource, 0)
        for _ in range(total):
            hand[rng.choice(list(Resource))] += 1
        p.resources = hand
        p.development = [(rng.choice(['knight', 'victory_point', 'monopoly', 'road_building', 'year_of_plenty']),
                          turn) for _, turn in p.development]
    return g


def _hands(worlds):
    from catan_ai.engine import RESOURCES
    return None if worlds is None else [(w, [[p.resources[r] for r in RESOURCES] for p in world.players])
                                        for w, world in worlds]


@pytest.mark.parametrize('name', ['make_r19_kw4_seat', 'make_r19_kw16_seat'])
def test_kworld_reads_no_hidden_information(name):
    _local_weights()
    from catan_ai.observation import Observation
    from scripts import trade_answers_r15 as ta
    _, _, _, states = _game('make_r19_kw4_seat')
    a = _bot(name, random.Random(SEED * 17 + 1))
    rng = random.Random(5)

    def view(game, s):
        v = Observation.for_policy(game, s, a)
        a.net.bind(v)
        a._kw_cache = None
        return v

    def decide(game, s):
        v = view(game, s)
        base, worlds = a._kw_worlds(v, s)
        for _, world in worlds or ():   # every dealt world keeps the public counts and the bank
            for o, p in enumerate(world.players):
                assert sum(p.resources.values()) == v.players[o].resource_count
            assert all(sum(p.resources[r] for p in world.players) <= 19 for r in base.players[s].resources)
        if v.phase == 'actions':
            out = (a._pick(v, s), a.ranked_offers(v, s))
        else:
            out = a.choose(v, s)
        return _hands(worlds), out
    picked = [(g, p) for g, p in states if g.phase == 'actions'][::5][:24]
    answers = [(g, p) for g, p in states if g.phase == 'trade_response' and g.trade_offer is not None][:8]
    assert answers, 'no trade answer in the reference game'
    sampled = hands = 0
    for game, s in picked + answers:
        first = decide(game, s)
        hidden = _redeal(game, s, rng)
        hands += any(hidden.players[o].resources != game.players[o].resources for o in range(4) if o != s)
        assert decide(hidden, s) == first
        sampled += first[0] is not None
    assert sampled > 0 and hands > 0
    assert a.kw_stats['answer_sampled'] > 0 and a.kw_stats['offer_sampled'] > 0
    assert all(ta.answer_options(Observation.for_policy(g, p, a)) for g, p in answers)


def test_merged_scores_equal_the_unmerged_oracle():
    """Codex HOLD #537 (2): on real decisions, the merged worlds give the same plan values, TO offers and worlds' total
    weight as the K unmerged samples of weight 1/K."""
    _local_weights()
    from catan_ai.observation import Observation
    _, _, _, states = _game('make_r19_kw4_seat')
    a = _bot('make_r19_kw16_seat', random.Random(SEED * 17 + 1))
    picked = [(g, p) for g, p in states if g.phase == 'actions'][::6][:12]
    compared = 0
    for game, s in picked:
        out = []
        for merge in (True, False):
            a.KW_MERGE = merge
            v = Observation.for_policy(game, s, a)
            a.net.bind(v)
            a._kw_cache = None
            _, worlds = a._kw_worlds(v, s)
            seqs = a._openhex_sequences(v, s)
            scored = a._score_sequences(v, s, seqs)
            out.append((worlds, [(json.dumps(q, sort_keys=True), val) for q, val, _ in scored], a.ranked_offers(v, s)))
        (wm, sm, om), (wu, su, ou) = out
        if wm is None:
            continue
        compared += 1
        assert abs(sum(w for w, _ in wm) - 1) < 1e-12 and all(w == 1 / 16 for w, _ in wu) and len(wu) == 16
        assert [q for q, _ in sm] == [q for q, _ in su]
        assert all(abs(x - y) < 1e-9 or x == y for (_, x), (_, y) in zip(sm, su))
        assert [o for _, o in om] == [o for _, o in ou]
        assert all(abs(x - y) < 1e-12 for (x, _), (y, _) in zip(om, ou))
    del a.KW_MERGE
    assert compared > 0


# ------------------------------------------------------------------------------------------- arena
@needs_openhex
def test_kworld_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    from tools.openhex import arena
    submitted = []
    submit = LocalTable.submit

    def recording(self, color, action):
        submitted.append((color, action))
        return submit(self, color, action)
    monkeypatch.setattr(LocalTable, 'submit', recording)
    row = arena.play_game(306, 2, [KW4_SPEC, R19_SPEC, R19_SPEC, 'native:random'], max_actions=1500)[0]
    assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    counted = row['diagnostics'][row['candidate_position']]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert row['reply_fallbacks'][row['candidate_position']] == 0
    assert submitted
