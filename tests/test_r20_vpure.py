"""Release 20 with P1 removed and #474's P1-free value placement (``scripts/r20_vpure.py``, seat
``make_r20_vpure_seat``; placement in ``scripts/value_placement_pure.py``).

No weights: arena routing; declared constants; the ``no_p1`` guard; perspective scoring (rows of another seat are
scored inside ``seat_rows``); the greedy rollout equals a hand-played greedy setup under a perspective-dependent stub;
in-place rows equal applied afterstates and every pick is legal over 100 seeds; picks read no hidden information.

Cython + local c01vm (and the Release 20 checkpoints): P1 is never opened or constructed; the class is the stock fast
seat with the mixin in front; float32 attestation requires no setup net and leaves the stock attestation untouched;
flags off replays the stock fast seat byte for byte; vpure self-play is legal and after setup is Release 20 move for
move; float64 and float32 Accelerate traces are identical; decisions are deterministic and ignore hidden information;
arena games are healthy and the seat counts strictly."""
import copy
from contextlib import contextmanager
import functools
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import r20_vpure as rv  # noqa: E402
from scripts import value_placement_pure as vpp  # noqa: E402

STEM = 'checkpoints/value-c01vm'
SPEC = f'plugin:scripts.r20_vpure:make_r20_vpure_seat:{STEM}'
R20 = f'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:{STEM}'


# ------------------------------------------------------------------------------------------------ no weights
def test_arena_routes_the_vpure_seat(monkeypatch):
    from scripts import openhex_arena as oa
    assert oa._fast_v3(SPEC) and oa._vpure(SPEC) and not oa._vpure(R20) and oa._closer_arm(SPEC) is None
    assert oa._swap_seat(SPEC)[0] == STEM
    with pytest.raises(ValueError, match='Release 20'):
        rv.make_vpure_planner('checkpoints/value-t15c', random.Random(0))
    seen, built = [], []
    monkeypatch.setattr(rv, 'traces', lambda *a: seen.append(a) or ['t'])
    monkeypatch.setattr(rv, 'make_vpure_planner', lambda stem, rng, *a: built.append(stem) or 'bot')
    assert oa._traces(SPEC, 5, 1, 'float64') == ['t'] and seen == [(STEM, 5, 1, 'float64')]
    assert oa._attested(SPEC) == 'bot' and built == [STEM]
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat('plugin:scripts.r20_vpure:make_r20_vpure_seat:checkpoints/value-t15c')
    with pytest.raises(oa.AdmissionRefused):
        oa._swap_seat(f'plugin:scripts.r20_vpure:make_r20_x_seat:{STEM}')


def test_declared_constants():
    assert (vpp.M, vpp.N, vpp.OPPONENT, vpp.CHUNK) == (16, 1, 'greedy', 256)
    assert rv.STEM == STEM and rv.FACTORY == 'make_r20_vpure_seat' and rv.ENABLED


def test_no_p1_guard_passes_other_loads_through_and_attach_refuses_a_p1_bot(monkeypatch):
    from catan_ai import value_arms_serving as vas
    calls = []
    monkeypatch.setattr(vas, '_load_pinned', lambda stem, pins, arm: calls.append(stem) or f'net:{stem}')
    with vpp.no_p1():
        assert vas._load_pinned('p1', vas.PLACEMENT_ARMS, 'p1') is None
        assert vas._load_pinned('t12s', vas.T12_ARMS, 't12s') == 'net:t12s'
    assert calls == ['t12s'] and vas._load_pinned('p1', None, 'p1') == 'net:p1'   # restored
    with pytest.raises(ValueError, match='without P1'):
        vpp.attach(SimpleNamespace(setup_net=object()))


def test_attestation_swap_is_scoped_to_the_build():
    from catan_ai import arena_tiles
    real = arena_tiles.attest
    with rv._attest_without_p1():
        assert arena_tiles.attest is vpp.attest
    assert arena_tiles.attest is real
    with pytest.raises(RuntimeError):
        with rv._attest_without_p1():
            raise RuntimeError
    assert arena_tiles.attest is real


class _StubNet:
    """Numpy-free stand-in for a value net: a fixed linear read of the row, shifted by the perspective context (so a
    row scored in the wrong seat's context scores differently). ``seat_rows`` as ``V3ServingNet``'s."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.w = {i: rng.uniform(-1, 1) for i in rng.sample(range(1400), 200)}
        self.ctx = None
        self.calls = []

    @contextmanager
    def seat_rows(self, seat):
        prev, self.ctx = self.ctx, seat
        try:
            yield self
        finally:
            self.ctx = prev

    def logits(self, rows):
        self.calls.append((self.ctx, len(rows)))
        shift = 0.0 if self.ctx is None else 0.37 * (self.ctx + 1)
        return [sum(float(r[i]) * w for i, w in self.w.items() if i < len(r)) * (1 + shift) + shift for r in rows]


def test_rows_of_other_seats_score_in_their_context():
    net = _StubNet(1)
    rows = [[0.5] * 1400]
    assert vpp.seat_logits(net, rows, 2, 2) == vpp.logits(net, rows) and net.calls[-1] == (None, 1)
    with net.seat_rows(3):
        want = net.logits(rows)
    assert vpp.seat_logits(net, rows, 3, 2) == want and net.calls[-1] == (3, 1) and net.ctx is None
    v2 = SimpleNamespace(logits=net.logits)   # a v2 net: no perspective context, scored as before
    assert vpp.seat_logits(v2, rows, 3, 2) == vpp.logits(v2, rows) == vpp.logits(net, rows)


def test_rollouts_are_the_greedy_rule_in_each_placing_seats_context():
    """A finished rollout equals playing the rest of setup by hand with argmax one-step value from the placing seat,
    each seat's rows scored in that seat's context (our own in the bound one); one batch per setup step."""
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from scripts.value_placement import _child
    net = _StubNet(3)
    for first in (0, 2):
        game = Game.new([f'p{i}' for i in range(4)], 77 + first)
        while game.current != first:
            game.apply(game.current, game.legal_actions(game.current)[0])
        game.apply(first, game.legal_actions(first)[5])
        ro = vpp._Greedy(net, first)
        got = ro.finish([game.clone()])[0]
        want, steps = game, 0
        while want.phase in vpp.SETUP:
            p = want.current
            legal = want.legal_actions(p)
            rows = [encode_world(_child(want, p, a), p) for a in legal]
            v = vpp.seat_logits(net, rows, p, first)
            want.apply(p, legal[max(range(len(v)), key=v.__getitem__)])
            steps += 1
        assert [(sorted(pl.settlements), sorted(pl.roads)) for pl in got.players] == \
            [(sorted(pl.settlements), sorted(pl.roads)) for pl in want.players]
        assert ro.batches == steps


def _stub(game, net=None):
    # no setup_net attribute at all: any P1 call would raise
    return SimpleNamespace(_world=lambda view: copy.deepcopy(game), net=net or _StubNet(2))


def test_rows_equal_applied_afterstates_and_picks_are_legal_over_100_seeds(monkeypatch):
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.value_placement import _child
    monkeypatch.setattr(vpp, 'M', 3)   # small, for CI time; legality does not depend on it
    checked = 0
    for s in range(100):
        game = Game.new([f'p{i}' for i in range(4)], 9000 + s)
        while game.phase in vpp.SETUP:
            p = game.current
            view = Observation.for_policy(game, p, None)
            legal = view.legal_actions(p)
            if s % 10 == 0:
                _, step_legal, rows = vpp.step_rows(game, encode_world)
                assert step_legal == legal
                for a, row in zip(legal, rows):
                    assert list(row) == list(encode_world(_child(game, p, a), p))
                    checked += 1
            action, diag = vpp.choose_setup(_stub(game), view, p)
            assert action in legal and diag['candidates'] <= 3
            game.apply(p, action)
        assert game.phase == 'roll' and all(len(pl.settlements) == 2 and len(pl.roads) == 2 for pl in game.players)
    assert checked > 500


def _redeal(game, s, rng):
    """Hidden information redealt: the development deck order and every opponent's hand (same counts)."""
    from catan_ai.engine import Resource
    g = copy.deepcopy(game)
    rng.shuffle(g.deck)
    for o, p in enumerate(g.players):
        if o != s and sum(p.resources.values()):
            total = sum(p.resources.values())
            hand = dict.fromkeys(Resource, 0)
            for _ in range(total):
                hand[rng.choice(list(Resource))] += 1
            p.resources = hand
    return g


def test_picks_read_no_hidden_information_stub(monkeypatch):
    """The setup world is the seat's view projection: redealing the deck and opponents' hands changes no pick."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    monkeypatch.setattr(vpp, 'M', 4)
    rng = random.Random(5)
    for s in range(6):
        game = Game.new([f'p{i}' for i in range(4)], 9500 + s)
        while game.phase in vpp.SETUP:
            p = game.current
            view = Observation.for_policy(game, p, None)
            hidden = _redeal(game, p, rng)
            # the stub world is built from the redealt game's public projection, as planner._world builds it from a view
            from catan_ai.tactical import public_projection
            a = vpp.choose_setup(_stub(public_projection(view)), view, p)
            hv = Observation.for_policy(hidden, p, None)
            assert vpp.choose_setup(_stub(public_projection(hv)), hv, p) == a
            game.apply(p, a[0])


def test_vpure_class_needs_the_fast_r20_planner():
    pytest.importorskip('torch')
    with pytest.raises(TypeError):
        rv.vpure_class(object, True)


# ------------------------------------------------------------------------------------------------ native (weights)
def _native_ready():
    return os.environ.get('CATAN_ENGINE') == 'cython' and all(
        (ROOT / f'checkpoints/{n}.npz').exists() for n in ('value-c01vm', 'u158', 'value_tiles_va_p1',
                                                            'value_tiles_va_t12s', 'value_tiles_va_t9'))


native = pytest.mark.skipif(not _native_ready(), reason='needs Cython and the local Release 20 checkpoints')


@native
def test_p1_is_never_opened_or_constructed(monkeypatch):
    from catan_ai import tiles_value
    from catan_ai import value_arms_serving as vas
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    loaded, opened, pinned = [], [], []
    real_load, real_bytes, real_pinned = tiles_value.load_tiles_value_net, Path.read_bytes, vas._load_pinned
    monkeypatch.setattr(tiles_value, 'load_tiles_value_net',
                        lambda path, *a, **k: loaded.append(str(path)) or real_load(path, *a, **k))
    monkeypatch.setattr(Path, 'read_bytes', lambda self: opened.append(str(self)) or real_bytes(self))
    monkeypatch.setattr(vas, '_load_pinned', lambda stem, pins, arm: pinned.append(stem) or real_pinned(stem, pins, arm))
    bot = rv.make_vpure_planner(STEM, random.Random(7), 'float64')
    assert pinned == ['p1'] or pinned == []   # the guard intercepts the P1 call before the real loader
    assert not any('va_p1' in p for p in loaded + opened), [p for p in loaded + opened if 'p1' in p]
    assert bot.setup_net is None and type(bot).__mro__[1] is vpp.PureValuePlacementMixin
    game = Game.new([f'p{i}' for i in range(4)], 41)
    while game.phase in vpp.SETUP:   # every seat is this bot: a P1 call would raise on setup_net None
        p = game.current
        game.apply(p, bot.choose(Observation.for_policy(game, p, bot), p))
    assert bot.vpure_stats['settlements'] == 8 and bot.vpure_stats['roads'] == 8 and bot.vpure_stats['rows'] > 0
    assert bot.vplace_stats['settlements'] == 0   # Release 20's vplace never ran
    assert bot.setup_net is None and not any('va_p1' in p for p in loaded + opened)


@native
def test_vpure_is_the_stock_fast_seat_with_the_mixin_in_front():
    from scripts.value_swap_seat import PINS_V3
    from scripts.vpto_perf_v3 import make_fast_planner
    r20 = make_fast_planner(STEM, random.Random(7), 'float64')
    bot = rv.make_vpure_planner(STEM, random.Random(7), 'float64')
    off = rv.make_vpure_planner(STEM, random.Random(7), 'float64', on=False)
    assert type(bot).__mro__[1] is type(off).__mro__[1] is vpp.PureValuePlacementMixin
    names = [c.__name__ for c in type(r20).__mro__]   # the per-build recomposed classes are distinct objects
    assert [c.__name__ for c in type(bot).__mro__[2:]] == names == [c.__name__ for c in type(off).__mro__[2:]]
    assert bot.VPURE and not off.VPURE and bot.VPLACE and off.VPLACE
    assert bot.net.inner.meta['npz_sha256'] == r20.net.inner.meta['npz_sha256'] == PINS_V3[STEM][1]
    assert bot.setup_net is None and r20.setup_net is not None and off.setup_net is not None
    assert bot.rng.getstate() == r20.rng.getstate() == off.rng.getstate()
    assert bot.admission_identity()['placement'].startswith('value-only lookahead (no P1): M=16')
    assert off.admission_identity() == r20.admission_identity()


@native
def test_float32_attestation_requires_no_setup_net(monkeypatch):
    from catan_ai import arena_tiles
    from catan_ai.arena_tiles import ENV
    if rv_native_kernel() is None:
        pytest.skip('v3 Accelerate kernel not active')
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setenv(ENV, 'float32')
    real = arena_tiles.attest
    bot = rv.make_vpure_planner(STEM, random.Random(0))   # attests under the bound dtype
    assert arena_tiles.attest is real
    assert bot.setup_net is None and vpp.attest(bot) is bot
    with pytest.raises(ValueError):
        real(bot)   # the P1 seats' attestation refuses it
    from scripts.vpto_perf_v3 import make_fast_planner
    stock = make_fast_planner(STEM, random.Random(0))
    with pytest.raises(ValueError):
        vpp.attest(stock)   # and the vpure attestation refuses a seat with P1


def rv_native_kernel():
    from scripts.value_swap_seat import native_kernel_v3
    return native_kernel_v3()


@native
def test_flags_off_replays_the_stock_fast_seat():
    from scripts.vpto_perf_v3 import traces
    seed = 26999990
    assert rv.traces(STEM, seed, 1, 'float64', on=False) == traces(STEM, seed, 1, 'float64')


@native
def test_vpure_self_play_is_legal_and_after_setup_is_r20_move_for_move():
    """Four vpure seats play a whole game through ``Game.apply`` (raises on any illegal move); four stock Release 20
    seats with the same seeds, forced to the same setup actions, then choose every later action identically."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    s = 26999991

    def run(on, forced=None):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [rv.make_vpure_planner(STEM, random.Random(s * 17 + i + 1), 'float64', on) for i in range(4)]
        trace = []
        while game.winner is None and game.turn < 1000:
            p = game.current
            if forced is not None and game.phase in vpp.SETUP:
                action = forced[len(trace)][1]
            else:
                action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            game.apply(p, action)
        return trace, (game.winner, game.turn)

    got, end = run(True)
    stock, _ = run(False)
    assert got[:16] != stock[:16]   # the arm changes setup
    want, want_end = run(False, forced=got)
    assert want == got and want_end == end


@native
def test_float64_and_float32_traces_are_identical():
    if rv_native_kernel() is None:
        pytest.skip('v3 Accelerate kernel not active')
    seed = 26999992
    assert rv.traces(STEM, seed, 2, 'float64') == rv.traces(STEM, seed, 2, 'float32')


@functools.lru_cache(maxsize=1)
def _setups():
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    game = Game.new([f'p{i}' for i in range(4)], 41)
    bots = [rv.make_vpure_planner(STEM, random.Random(41 * 17 + i + 1), 'float64') for i in range(4)]
    while game.phase in vpp.SETUP:
        p = game.current
        out.append((copy.deepcopy(game), p))
        game.apply(p, bots[p].choose(Observation.for_policy(game, p, bots[p]), p))
    return out


@native
def test_vpure_is_deterministic_and_reads_no_hidden_information():
    from catan_ai.observation import Observation
    a = rv.make_vpure_planner(STEM, random.Random(1), 'float64')
    b = rv.make_vpure_planner(STEM, random.Random(99), 'float64')
    rng = random.Random(5)
    setups = _setups()
    assert len(setups) == 16
    for game, s in setups:
        view = Observation.for_policy(game, s, a)
        a.net.bind(view)
        b.net.bind(view)
        first, diag = vpp.choose_setup(a, view, s)
        assert vpp.choose_setup(a, view, s) == (first, diag) and vpp.choose_setup(b, view, s)[0] == first
        state = a.rng.getstate()
        assert a.choose(view, s) == first
        assert a.rng.getstate() == state   # the setup decision draws no planner RNG
        hidden = _redeal(game, s, rng)
        assert hidden.deck != game.deck
        hv = Observation.for_policy(hidden, s, a)
        a.net.bind(hv)
        assert vpp.choose_setup(a, hv, s) == (first, diag)


@native
def test_vpure_seat_is_healthy_and_counts_strictly(monkeypatch):
    from tools.openhex.client import REFERENCE
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('needs local OpenHex')
    from catan_ai.arena_tiles import ENV
    from tools.openhex import arena
    if rv_native_kernel() is None:
        pytest.skip('v3 Accelerate kernel not active')
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setenv(ENV, 'float32')
    row = arena.play_game(26999993, 1, [SPEC, R20, R20, 'native:random'], max_actions=1500)[0]
    assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    counted = row['diagnostics'][row['candidate_position']]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert row['reply_fallbacks'][row['candidate_position']] == 0
