"""Release 16 + P1-free value placement (``scripts/value_placement_pure.py``; seat ``make_r16_vpure_seat``).

* routing: the seat resolves to (t15c, the vpure base) for float32 qualification and attestation;
* P1 is never loaded or called: the built planner has no setup net, the P1 export is never opened, a whole setup
  runs with ``setup_net`` None, and the float32 attestation requires its absence;
* the in-place settlement and road rows equal the copied-and-applied afterstate rows, and every pick is legal over
  100 seeds (stub nets);
* decisions are deterministic and read no hidden information (redealt deck and hands leave every pick unchanged);
* after setup the seat is Release 16 move for move; arm off it is Release 16 everywhere (native and arena);
* arm on, arena games are healthy (0 rejected actions) and the seat counts strictly with 0 fallbacks."""
import copy
import functools
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_placement_pure as vpp  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
VPURE = f'{cli.SWAP_MODULE}make_r16_vpure_seat:{T15C}'
R16_BASE = seat.FACTORY_BASES['make_r15_ta_value_seat']
VP_BASE = seat.FACTORY_BASES['make_r16_vpure_seat']
FIELD = ['native:random', 'native:random', 'native:random']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_vpure_seat_routes_to_its_base(monkeypatch):
    assert seat.VPURE_BASES == {VP_BASE: R16_BASE} and VP_BASE in seat.BASES
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    assert cli._swap_seat(VPURE) == (T15C, VP_BASE)
    assert cli._traces(VPURE, 5, 1, 'float64') == ['t'] and got[-1] == (T15C, VP_BASE)
    cli._attested(VPURE)
    assert built[-1] == (T15C, VP_BASE)
    config = {'matchups': [{'candidate': VPURE, 'opponents': [R16, R16, R16]}]}
    assert cli._swap_seats(config) == sorted([R16, VPURE]) and cli._ours_policies(config) == []


def test_declared_constants():
    assert (vpp.M, vpp.N, vpp.OPPONENT, vpp.CHUNK) == (16, 1, 'greedy', 256)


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


class _StubNet:
    """Deterministic, numpy-free stand-in for a tiles net: a fixed linear read of the row."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.w = {i: rng.uniform(-1, 1) for i in rng.sample(range(1400), 200)}

    def logits(self, rows):
        return [sum(float(r[i]) * w for i, w in self.w.items() if i < len(r)) for r in rows]


def _stub(game):
    # no setup_net attribute at all: any P1 call would raise
    return SimpleNamespace(_world=lambda view: copy.deepcopy(game), net=_StubNet(2))


def test_rows_equal_applied_afterstates_and_picks_are_legal_over_100_seeds(monkeypatch):
    """100 seeds of full setups chosen by vplace-pure (stub value net, small M): every in-place settlement and road
    row equals the copied-and-applied engine afterstate row, and every chosen settlement and road is legal."""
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


def test_rollouts_are_the_greedy_rule_for_every_seat():
    """A finished rollout equals playing the rest of setup by hand with argmax one-step value from the placing seat."""
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from scripts.value_placement import _child
    net = _StubNet(3)
    game = Game.new([f'p{i}' for i in range(4)], 77)
    game.apply(0, game.legal_actions(0)[5])
    ro = vpp._Greedy(net, 0)
    got = ro.finish([game.clone()])[0]
    want = game
    while want.phase in vpp.SETUP:
        p = want.current
        legal = want.legal_actions(p)
        v = net.logits([encode_world(_child(want, p, a), p) for a in legal])
        want.apply(p, legal[max(range(len(v)), key=v.__getitem__)])
    assert [(sorted(pl.settlements), sorted(pl.roads)) for pl in got.players] == \
        [(sorted(pl.settlements), sorted(pl.roads)) for pl in want.players]
    assert ro.batches == 15   # one batch per remaining setup step


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_t9', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_p1_is_never_loaded_or_called(monkeypatch):
    _local_weights()
    from catan_ai import tiles_value
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    loaded, real = [], tiles_value.load_tiles_value_net
    monkeypatch.setattr(tiles_value, 'load_tiles_value_net', lambda path, *a, **k: loaded.append(str(path)) or
                        real(path, *a, **k))
    bot = seat.make_planner(T15C, random.Random(7), 'float64', VP_BASE)
    assert loaded and not any('value_tiles_va_p1' in p for p in loaded), loaded
    assert bot.setup_net is None and type(bot).__mro__[1] is vpp.PureValuePlacementMixin
    game = Game.new([f'p{i}' for i in range(4)], 41)
    while game.phase in vpp.SETUP:   # every seat is this bot: a P1 call would raise on setup_net None
        p = game.current
        game.apply(p, bot.choose(Observation.for_policy(game, p, bot), p))
    assert bot.vplace_stats['settlements'] == 8 and bot.vplace_stats['roads'] == 8
    assert bot.setup_net is None and not any('value_tiles_va_p1' in p for p in loaded)


def test_vpure_planner_is_r16_with_the_mixin_in_front():
    _local_weights()
    r16 = seat.make_planner(T15C, random.Random(7), base=R16_BASE)
    bot = seat.make_planner(T15C, random.Random(7), base=VP_BASE)
    mro, want = type(bot).__mro__, type(r16).__mro__
    assert mro[1] is vpp.PureValuePlacementMixin and [c.__name__ for c in mro[2:]] == [c.__name__ for c in want]
    assert mro[5:] == want[3:]
    assert bot.VPLACE and bot.TA == 'value' and bot.cfg == r16.cfg and bot.model is r16.model
    assert bot.net.meta['npz_sha256'] == r16.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert bot.setup_net is None and r16.setup_net is not None
    assert bot.rng.getstate() == r16.rng.getstate() and bot.joint_sha256 == r16.joint_sha256
    assert bot.admission_identity()['placement'].startswith('value-only lookahead (no P1): M=16')


def test_float32_attestation_requires_no_setup_net(monkeypatch):
    _local_weights()
    from catan_ai.arena_tiles import ENV, attest
    from catan_ai.tiles_value import native_accel_binary
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    if native_accel_binary() is None:
        pytest.skip('Accelerate kernel not active (CATAN_ENGINE=cython on macOS)')
    monkeypatch.setenv(ENV, 'float32')
    bot = seat.make_planner(T15C, random.Random(0), base=VP_BASE)   # attests under the bound dtype
    assert bot.setup_net is None and vpp.attest(bot) is bot
    with pytest.raises(ValueError):
        attest(bot)   # the P1 seats' attestation would refuse it


@functools.lru_cache(maxsize=1)
def _setups():
    """(game copy, seat) at every setup decision of a seeded setup played by the vpure planner."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    game = Game.new([f'p{i}' for i in range(4)], 41)
    bots = [seat.make_planner(T15C, random.Random(41 * 17 + i + 1), 'float64', VP_BASE) for i in range(4)]
    while game.phase in vpp.SETUP:
        p = game.current
        out.append((copy.deepcopy(game), p))
        game.apply(p, bots[p].choose(Observation.for_policy(game, p, bots[p]), p))
    return out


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


def test_vpure_is_deterministic_and_reads_no_hidden_information():
    _local_weights()
    from catan_ai.observation import Observation
    a = seat.make_planner(T15C, random.Random(1), 'float64', VP_BASE)
    b = seat.make_planner(T15C, random.Random(99), 'float64', VP_BASE)
    rng = random.Random(5)
    setups = _setups()
    assert len(setups) == 16
    for game, s in setups:
        view = Observation.for_policy(game, s, a)
        first, diag = vpp.choose_setup(a, view, s)
        assert vpp.choose_setup(a, view, s) == (first, diag) and vpp.choose_setup(b, view, s)[0] == first
        state = a.rng.getstate()
        assert a.choose(view, s) == first
        assert a.rng.getstate() == state   # the setup decision draws no planner RNG
        hidden = _redeal(game, s, rng)
        assert hidden.deck != game.deck
        assert vpp.choose_setup(a, Observation.for_policy(hidden, s, a), s) == (first, diag)


def test_vpure_after_setup_is_r16_move_for_move():
    """Native self-play: four vpure seats play a whole game; four Release 16 seats with the same seeds, given the same
    setup actions, then choose every later action identically."""
    _local_weights()
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    s = 173

    def play(base, forced=None):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', base) for i in range(4)]
        trace, k = [], 0
        while game.winner is None and game.turn < 1000:
            p = game.current
            if forced is not None and game.phase in vpp.SETUP:
                action = forced[k][1]
            else:
                action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            k += 1
            game.apply(p, action)
        return trace, (game.winner, game.turn)

    got, end = play(VP_BASE)
    r16_setup, _ = play(R16_BASE)
    assert got[:16] != r16_setup[:16]   # the arm changes setup
    want, want_end = play(R16_BASE, forced=got)
    assert want == got and want_end == end


def test_vpure_off_equals_r16_in_native_self_play(monkeypatch):
    _local_weights()
    want = seat.traces(T15C, 173, 1, 'float64', base=R16_BASE)
    monkeypatch.setattr(vpp, 'ENABLED', False)
    assert seat.traces(T15C, 173, 1, 'float64', base=VP_BASE) == want
    monkeypatch.setattr(vpp, 'ENABLED', True)
    assert seat.traces(T15C, 173, 1, 'float64', base=VP_BASE) != want


# ------------------------------------------------------------------------------------------- arena
def _play(monkeypatch, spec, field=FIELD, games=((172, 0),)):
    from tools.openhex import arena
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(s, rotation, [spec, *field], max_actions=1500)[0] for s, rotation in games]
    for row in rows:
        assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


@needs_openhex
def test_vpure_off_equals_the_r16_seat_in_arena(monkeypatch):
    _local_weights()
    want, want_rows, _ = _play(monkeypatch, R16)
    monkeypatch.setattr(vpp, 'ENABLED', False)
    got, got_rows, _ = _play(monkeypatch, VPURE)
    assert got_rows == want_rows and got == want


@needs_openhex
def test_vpure_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    _, _, rows = _play(monkeypatch, VPURE, [R16, R16, 'native:random'], games=((306, 2),))
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
