"""Release 16 + value-net placement (``scripts/value_placement.py``; seat ``value_swap_seat.make_r16_vplace_seat``).

* routing: the seat resolves to (t15c, the vplace base) for float32 qualification and attestation;
* the built planner is the Release 16 planner with ``ValuePlacementMixin`` in front and nothing else changed;
* the in-place P1 rows equal the copied-and-applied afterstate rows (exact), and every pick is legal over 100 seeds;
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
from scripts import value_placement as vp  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
VPLACE = f'{cli.SWAP_MODULE}make_r16_vplace_seat:{T15C}'
R16_BASE = seat.FACTORY_BASES['make_r15_ta_value_seat']
VP_BASE = seat.FACTORY_BASES['make_r16_vplace_seat']
FIELD = ['native:random', 'native:random', 'native:random']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_vplace_seat_routes_to_its_base(monkeypatch):
    assert seat.VPLACE_BASES == {VP_BASE: R16_BASE} and VP_BASE in seat.BASES
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    assert cli._swap_seat(VPLACE) == (T15C, VP_BASE)
    assert cli._traces(VPLACE, 5, 1, 'float64') == ['t'] and got[-1] == (T15C, VP_BASE)
    cli._attested(VPLACE)
    assert built[-1] == (T15C, VP_BASE)
    config = {'matchups': [{'candidate': VPLACE, 'opponents': [R16, R16, R16]}]}
    assert cli._swap_seats(config) == sorted([R16, VPLACE]) and cli._ours_policies(config) == []


def test_declared_constants():
    assert (vp.K, vp.N, vp.TAU, vp.M) == (8, 6, 0.2, 12)


class _StubNet:
    """Deterministic, numpy-free stand-in for a tiles net: a fixed linear read of the row."""

    def __init__(self, seed):
        rng = random.Random(seed)
        self.w = {i: rng.uniform(-1, 1) for i in rng.sample(range(1400), 200)}

    def logits(self, rows):
        return [sum(float(r[i]) * w for i, w in self.w.items() if i < len(r)) for r in rows]


def _stub(game):
    return SimpleNamespace(_world=lambda view: copy.deepcopy(game), setup_net=_StubNet(1), net=_StubNet(2))


def test_spot_rows_equal_applied_afterstates_and_picks_are_legal_over_100_seeds(monkeypatch):
    """100 seeds of full setups chosen by the lookahead (stub nets, small K/N/M): every in-place P1 row equals the
    copied-and-applied engine afterstate row, and every chosen settlement and road is legal."""
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    for name, value in (('N', 2), ('K', 2), ('M', 4)):   # small, for CI time; legality does not depend on them
        monkeypatch.setattr(vp, name, value)
    checked = 0
    for s in range(100):
        game = Game.new([f'p{i}' for i in range(4)], 9000 + s)
        while game.phase in vp.SETUP:
            p = game.current
            view = Observation.for_policy(game, p, None)
            legal = view.legal_actions(p)
            if game.phase == 'setup_settlement' and s % 10 == 0:
                for a in legal:
                    want = encode_world(vp._child(game, p, a), p)
                    assert list(vp.spot_row(game, p, a['vertex'], encode_world)) == list(want)
                    checked += 1
            action, _ = vp.choose_setup(_stub(game), view, p)
            assert action in legal
            game.apply(p, action)
        assert game.phase == 'roll' and all(len(pl.settlements) == 2 and len(pl.roads) == 2 for pl in game.players)
    assert checked > 1000


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_vplace_planner_is_r16_with_the_mixin_in_front():
    _local_weights()
    r16 = seat.make_planner(T15C, random.Random(7), base=R16_BASE)
    bot = seat.make_planner(T15C, random.Random(7), base=VP_BASE)
    mro, want = type(bot).__mro__, type(r16).__mro__
    assert mro[1] is vp.ValuePlacementMixin and [c.__name__ for c in mro[2:]] == [c.__name__ for c in want]
    assert mro[5:] == want[3:]   # the per-build dev-card and trade-answer classes are rebuilt, the rest identical
    assert bot.VPLACE and bot.TA == 'value' and bot.cfg == r16.cfg and bot.model is r16.model
    assert bot.net.meta['npz_sha256'] == r16.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert bot.setup_net.meta['npz_sha256'] == r16.setup_net.meta['npz_sha256']
    assert bot.rng.getstate() == r16.rng.getstate() and bot.joint_sha256 == r16.joint_sha256
    assert bot.admission_identity()['placement'].startswith('value lookahead: K=8 N=6')
    assert 'placement' not in r16.admission_identity()


@functools.lru_cache(maxsize=1)
def _setups():
    """(game copy, seat) at every setup decision of a seeded setup played by the vplace planner."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for s in (41,):
        game = Game.new([f'p{i}' for i in range(4)], s)
        bots = [seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', VP_BASE) for i in range(4)]
        while game.phase in vp.SETUP:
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


def test_value_placement_is_deterministic_and_reads_no_hidden_information():
    _local_weights()
    from catan_ai.observation import Observation
    a = seat.make_planner(T15C, random.Random(1), 'float64', VP_BASE)
    b = seat.make_planner(T15C, random.Random(99), 'float64', VP_BASE)
    rng = random.Random(5)
    setups = _setups()
    assert len(setups) == 16
    for game, s in setups:
        view = Observation.for_policy(game, s, a)
        first, diag = vp.choose_setup(a, view, s)
        assert vp.choose_setup(a, view, s) == (first, diag) and vp.choose_setup(b, view, s)[0] == first
        state = a.rng.getstate()
        a.choose(view, s)
        assert a.rng.getstate() == state   # the setup decision draws no planner RNG
        hidden = _redeal(game, s, rng)
        assert hidden.deck != game.deck
        assert vp.choose_setup(a, Observation.for_policy(hidden, s, a), s) == (first, diag)


def test_vplace_after_setup_is_r16_move_for_move():
    """Native self-play: four vplace seats play a whole game; four Release 16 seats with the same seeds, given the
    same setup actions, then choose every later action identically."""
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
            if forced is not None and game.phase in vp.SETUP:
                action = forced[k][1]
            else:
                action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            k += 1
            game.apply(p, action)
        return trace, (game.winner, game.turn), bots

    got, end, bots = play(VP_BASE)
    assert sum(b.vplace_stats['settlement_flips'] + b.vplace_stats['road_flips'] for b in bots) > 0
    want, want_end, _ = play(R16_BASE, forced=got)
    assert want == got and want_end == end


def test_vplace_off_equals_r16_in_native_self_play(monkeypatch):
    _local_weights()
    want = seat.traces(T15C, 173, 1, 'float64', base=R16_BASE)
    monkeypatch.setattr(vp, 'ENABLED', False)
    assert seat.traces(T15C, 173, 1, 'float64', base=VP_BASE) == want
    monkeypatch.setattr(vp, 'ENABLED', True)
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
def test_vplace_off_equals_the_r16_seat_in_arena(monkeypatch):
    _local_weights()
    want, want_rows, _ = _play(monkeypatch, R16)
    monkeypatch.setattr(vp, 'ENABLED', False)
    got, got_rows, _ = _play(monkeypatch, VPLACE)
    assert got_rows == want_rows and got == want


@needs_openhex
def test_vplace_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    _, _, rows = _play(monkeypatch, VPLACE, [R16, R16, 'native:random'], games=((306, 2),))
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
