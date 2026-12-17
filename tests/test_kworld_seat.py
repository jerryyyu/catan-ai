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


def test_sampled_hands_keep_counts_floors_known_cards_and_supply():
    R = _res()
    est = {R[0]: 1.6, R[1]: 0.4, R[2]: 1.0, R[3]: 0.5, R[4]: 0.5}   # 4 cards
    sums = dict.fromkeys(R, 0)
    n = 4000
    rng = random.Random(3)
    for _ in range(n):
        supply = {r: 19 for r in R}
        hand = kw.sample_hand(rng, est, 4, supply)
        assert sum(hand.values()) == 4 and hand[R[0]] >= 1 and hand[R[2]] >= 1
        assert all(hand[r] <= est[r] + 1 for r in R)
        for r in R:
            sums[r] += hand[r]
    for r in R:   # the residual draw is unbiased up to sampling noise
        assert abs(sums[r] / n - est[r]) < 0.05, (r, sums[r] / n, est[r])
    supply = {r: 19 for r in R}
    supply[R[4]] = 0   # the bank holds no more of R[4]
    hand = kw.sample_hand(random.Random(1), est, 4, supply, known={R[1]: 1})
    assert hand[R[4]] == 0 and hand[R[1]] >= 1 and sum(hand.values()) == 4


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
    assert bots[0].admission_identity()['kworld'] == 'kworld-v1: K=1 beam=4x5 agg=mean-0.0sd'
    assert bots[0].kw_stats['plan_sampled'] == bots[0].kw_stats['offer_sampled'] == 0
    assert _game('make_r19_kw1_seat', s)[:2] == (want, want_end)


def test_k4_is_deterministic_samples_and_differs():
    _local_weights()
    first, end, bots, _ = _game('make_r19_kw4_seat')
    again, end2, _, _ = _play('make_r19_kw4_seat')
    assert (again, end2) == (first, end)
    stats = bots[0].kw_stats
    assert stats['plan_sampled'] > 0 and stats['offer_sampled'] > 0 and stats['worlds_distinct'] > stats['plan_sampled']
    assert bots[0].cfg['width'] == 4 and bots[0].admission_identity()['kworld'].startswith('kworld-v1: K=4 beam=4x5')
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
