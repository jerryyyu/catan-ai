"""R16-VP + value-net trade offers (seat ``value_swap_seat.make_r16_vp_to_seat``; experiments/vp-to-stack.json).

* routing: the seat resolves to (t15c, the stacked base) for float32 qualification and attestation;
* composition: R16-VP + TO = R16 + TO + vplace placement (``ValuePlacementMixin`` in front of the TO planner, which is
  ``ValueHeuristicMixin`` arm 'to' in front of Release 16); same constructor, RNG draws, weights and config;
* in setup it equals ``make_r16_vplace_seat`` (same state, same pick); after setup it equals ``make_r16_vh_to_seat``
  at every decision (native self-play, given the same setup), and the stacked game is the TO game on the VP setup;
* deterministic; the placement and offer decisions read no hidden information (redealt deck, hands, dev cards);
* in the arena it is healthy (0 rejected actions) and counts strictly with 0 fallbacks."""
import copy
import functools
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_heuristics_r16 as vh  # noqa: E402
from scripts import value_placement as vp  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
VP = f'{cli.SWAP_MODULE}make_r16_vplace_seat:{T15C}'
TO = f'{cli.SWAP_MODULE}make_r16_vh_to_seat:{T15C}'
VPTO = f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}'
R16_BASE = seat.FACTORY_BASES['make_r15_ta_value_seat']
VP_BASE = seat.FACTORY_BASES['make_r16_vplace_seat']
TO_BASE = seat.FACTORY_BASES['make_r16_vh_to_seat']
STACK = seat.FACTORY_BASES['make_r16_vp_to_seat']
SEED = 173
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_stack_seat_routes_to_the_vplace_over_to_base(monkeypatch):
    assert seat.STACK_BASES == {STACK: TO_BASE} and STACK in seat.BASES
    assert seat.VH_BASES[TO_BASE] == 'to' and seat.VPLACE_BASES == {VP_BASE: R16_BASE}   # release table untouched
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    assert cli._swap_seat(VPTO) == (T15C, STACK)
    assert cli._traces(VPTO, 5, 1, 'float64') == ['t'] and got[-1] == (T15C, STACK)
    cli._attested(VPTO)
    assert built[-1] == (T15C, STACK)
    config = {'matchups': [{'candidate': VPTO, 'opponents': [VP, VP, VP]}]}
    assert cli._swap_seats(config) == sorted([VP, VPTO]) and cli._ours_policies(config) == []


def test_stack_factory_is_the_r15_seat_on_the_stack_base(monkeypatch):
    calls = []
    monkeypatch.setattr(seat, 'make_r15_seat', lambda **kw: calls.append(kw) or 'seat')
    assert seat.make_r16_vp_to_seat(client=1, color='red', seed=9, arg=T15C) == 'seat'
    assert calls == [dict(client=1, color='red', seed=9, arg=T15C, counting=True, base=STACK)]


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_stack_is_r16_plus_to_plus_vplace_placement():
    """R16-VP + TO = R16 + TO + vplace placement: vp.attach on the TO planner, nothing else changed."""
    _local_weights()
    r16 = seat.make_planner(T15C, random.Random(7), base=R16_BASE)
    to = seat.make_planner(T15C, random.Random(7), base=TO_BASE)
    bot = seat.make_planner(T15C, random.Random(7), base=STACK)
    mro = type(bot).__mro__
    assert mro[1] is vp.ValuePlacementMixin and mro[3] is vh.ValueHeuristicMixin
    assert [c.__name__ for c in mro[2:]] == [c.__name__ for c in type(to).__mro__]
    assert type(bot).__name__ == f'ValuePlacement_on_{type(to).__name__}'
    assert mro[7:] == type(r16).__mro__[3:]   # per-build dev-card / TA classes are rebuilt, the rest identical
    assert bot.VPLACE and bot.VH == 'to' and bot.TA == 'value'
    assert bot.cfg == to.cfg == r16.cfg and bot.model is to.model is r16.model
    assert bot.net.meta['npz_sha256'] == to.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert bot.setup_net.meta['npz_sha256'] == to.setup_net.meta['npz_sha256']
    assert bot.rng.getstate() == to.rng.getstate() == r16.rng.getstate() and bot.joint_sha256 == r16.joint_sha256
    ident = bot.admission_identity()
    assert ident['placement'].startswith('value lookahead: K=8 N=6') and ident['value_heuristics'].startswith('to')
    assert ident['trade_answers'].startswith('value') and ident['value_arm'] == 't15c'


def _play(base, forced=None, s=SEED):
    """Native self-play of four ``base`` planners; ``forced`` replays the setup actions of another trace."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], s)
    bots = [seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', base) for i in range(4)]
    trace, states, k = [], [], 0
    while game.winner is None and game.turn < 1000:
        p = game.current
        states.append((copy.deepcopy(game), p))
        if forced is not None and game.phase in vp.SETUP:
            action = forced[k][1]
        else:
            action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
        trace.append((p, action))
        k += 1
        game.apply(p, action)
    return trace, (game.winner, game.turn), bots, states


@functools.lru_cache(maxsize=1)
def _games():
    return {'stack': _play(STACK)}


def test_stack_setup_is_vplace_and_after_setup_is_to_move_for_move():
    """Same seeds: the stacked setup is R16-VP's setup; given that setup, TO chooses every later action identically,
    so the stacked game is exactly R16 + TO on the VP setup (the composition the stack intends)."""
    _local_weights()
    got, end, bots, _ = _games()['stack']
    n_setup = 16
    vplace, _, _, _ = _play(VP_BASE)
    assert got[:n_setup] == vplace[:n_setup]
    assert sum(b.vplace_stats['settlement_flips'] + b.vplace_stats['road_flips'] for b in bots) > 0
    want, want_end, _, _ = _play(TO_BASE, forced=got)
    assert want == got and want_end == end
    assert sum(b.vh_stats['offer_calls'] for b in bots) > 0
    assert got != vplace   # TO changes play after the VP setup on this seed


def _fresh(base, i, s=SEED):
    return seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', base)


def test_stack_equals_vplace_at_setup_and_to_after_setup_given_the_same_state():
    """State by state: at each setup decision a fresh stacked planner and a fresh R16-VP planner (same seed) pick the
    same action; at each post-setup decision of our seat the TO offer ranking and served action agree."""
    _local_weights()
    from catan_ai.observation import Observation
    _, _, _, states = _games()['stack']
    setups = [(g, p) for g, p in states if g.phase in vp.SETUP]
    assert len(setups) == 16
    for game, p in setups:
        a, b = _fresh(STACK, p), _fresh(VP_BASE, p)
        assert a.choose(Observation.for_policy(game, p, a), p) == b.choose(Observation.for_policy(game, p, b), p)
    offers = [(g, p) for g, p in states if g.phase == 'actions'][:60]
    a, b = _fresh(STACK, 0), _fresh(TO_BASE, 0)
    checked = 0
    for game, p in offers:
        va, vb = Observation.for_policy(game, p, a), Observation.for_policy(game, p, b)
        assert vh.to_ranked(a, va, p) == vh.to_ranked(b, vb, p)
        checked += 1
    assert checked >= 20


def test_stack_is_deterministic():
    _local_weights()
    first = seat.traces(T15C, SEED, 1, 'float64', base=STACK)
    assert seat.traces(T15C, SEED, 1, 'float64', base=STACK) == first
    assert first != seat.traces(T15C, SEED, 1, 'float64', base=VP_BASE)
    assert first != seat.traces(T15C, SEED, 1, 'float64', base=TO_BASE)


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


def test_stack_reads_no_hidden_information():
    _local_weights()
    from catan_ai.observation import Observation
    _, _, _, states = _games()['stack']
    a = _fresh(STACK, 0)
    rng = random.Random(5)
    for game, s in [(g, p) for g, p in states if g.phase in vp.SETUP][::3]:
        first = vp.choose_setup(a, Observation.for_policy(game, s, a), s)
        hidden = _redeal(game, s, rng)
        assert hidden.deck != game.deck
        assert vp.choose_setup(a, Observation.for_policy(hidden, s, a), s) == first
    changed = 0
    for game, s in [(g, p) for g, p in states if g.phase == 'actions'][:40]:
        first = vh.to_ranked(a, Observation.for_policy(game, s, a), s)
        hidden = _redeal(game, s, rng)
        changed += any(hidden.players[o].resources != game.players[o].resources for o in range(4) if o != s)
        assert vh.to_ranked(a, Observation.for_policy(hidden, s, a), s) == first
    assert changed > 0


# ------------------------------------------------------------------------------------------- arena
@needs_openhex
def test_stack_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    from tools.openhex import arena
    submitted = []
    submit = LocalTable.submit

    def recording(self, color, action):
        submitted.append((color, action))
        return submit(self, color, action)
    monkeypatch.setattr(LocalTable, 'submit', recording)
    row = arena.play_game(306, 2, [VPTO, VP, VP, 'native:random'], max_actions=1500)[0]
    assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    counted = row['diagnostics'][row['candidate_position']]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert row['reply_fallbacks'][row['candidate_position']] == 0
    assert submitted
