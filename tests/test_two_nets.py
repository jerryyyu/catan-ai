"""Release 23's two value nets (scripts/two_nets.py): who answers what, the pinned pair, the robber rule, the exact game."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from scripts import r20_closer_dc as cd, turn_phase as tp, two_nets as tn  # noqa: E402

C02V = 'checkpoints/value-c02v'
needs_nets = pytest.mark.skipif(not all((ROOT / f'checkpoints/{f}.npz').exists() for f in (
    'value-c02v', 'value-c02m', 'u158', 'value_tiles_va_p1')), reason='needs the local exports')
needs_kernel = pytest.mark.skipif(os.environ.get('CATAN_ENGINE') != 'cython' or os.environ.get('CATAN_TILES_ACCEL') != '1',
                                  reason='float32 seats need the native engine and the Accelerate kernel')


# ------------------------------------------------------------------------------------------------ who answers what
def test_every_decision_has_one_net_and_the_turn_net_its_moments():
    assert set(tn.ANSWERS.values()) == {tn.PLAN, tn.TURN} == set(tn.PAIR)
    view = SimpleNamespace(trade_offer={'owner': 2})
    got = {d: tn.moments(d, view, 1) for d, net in tn.ANSWERS.items() if net == tn.TURN}
    assert got == {'offer a trade': {0: tp.WAIT, 1: tp.ACT, 2: tp.WAIT, 3: tp.WAIT},
                   'answer an offer': {1: tp.WAIT, 2: tp.ACT}, 'move the robber after a 7': {1: tp.ACT}}
    for decision in ('plan our turn', 'discard', 'set up', 'anything else'):
        with pytest.raises(ValueError, match='not a turn-net decision'):
            tn.moments(decision, view, 1)


class _Serving:
    """The surface of the seat's serving net that ``serving_class`` builds on."""

    def __init__(self):
        self.view, self.inner, self.rows = SimpleNamespace(seat=0), 'plan net', lambda x: np.full((1, 1797), 7.)

    @contextmanager
    def seat_rows(self, seat):
        rows, self.rows = self.rows, lambda x: np.full((1, 1797), float(seat))
        try:
            yield self
        finally:
            self.rows = rows


def test_the_turn_net_scores_only_named_seats_and_always_hands_back():
    net = _Serving()
    net.__class__ = tn.serving_class(_Serving)
    net.turn_net = 'turn net'
    phase, offer = tp.columns()
    plain = net.rows

    def moment():
        row = net.rows(None)[0]
        assert not row[offer].any()
        return tuple(p for p, c in phase.items() if row[c])
    with net.asking({0: tp.ACT, 2: tp.WAIT}):
        assert net.inner == 'turn net' and moment() == tp.ACT
        with net.seat_rows(2):
            assert net.rows(None)[0, 0] == 2 and moment() == tp.WAIT
        with pytest.raises(RuntimeError, match='without its moment'):
            with net.seat_rows(3):
                pass
        assert moment() == tp.ACT
        with pytest.raises(RuntimeError, match='already'):
            with net.asking({0: tp.ACT}):
                pass
        assert net.inner == 'turn net'
    assert net.inner == 'plan net' and net.rows is plain
    for wrong in ({2: tp.WAIT}, {}):                        # refused at the door
        with pytest.raises(RuntimeError, match='seat 0 without its moment'):
            with net.asking(wrong):
                raise AssertionError('entered')
        assert (net.inner, net.rows, net._moments) == ('plan net', plain, None)
    with net.asking({0: tp.WAIT}):                          # and the next good question works
        assert net.inner == 'turn net' and moment() == tp.WAIT


# ------------------------------------------------------------------------------------------------ the pair
@needs_nets
def test_a_mismatched_pair_is_refused_before_anything_loads(tmp_path, monkeypatch):
    from scripts import vpto_perf_v3
    monkeypatch.setattr(tn, 'ROOT', tmp_path)
    monkeypatch.setattr(vpto_perf_v3, 'make_fast_planner', lambda *_: pytest.fail('a net was loaded'))
    build = lambda stem=C02V: cd.make_closer_planner(stem, random.Random(0), 'float64', 'R23')  # noqa: E731
    with pytest.raises(FileNotFoundError):
        build()
    (tmp_path / 'checkpoints').mkdir()
    good = {f'{stem}.{kind}': (ROOT / f'{stem}.{kind}').read_bytes()
            for stem, *_ in tn.PAIR.values() for kind in ('npz', 'meta.json')}
    for name, raw in good.items():
        (tmp_path / name).write_bytes(raw)
    assert tn.check_pair(C02V)[0] == good['checkpoints/value-c02m.npz']
    for name, raw in good.items():                          # either net, either file
        (tmp_path / name).write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        with pytest.raises(ValueError, match='not the pinned (plan|turn) net'):
            build()
        (tmp_path / name).write_bytes(raw)
    with pytest.raises(ValueError, match='the plan net of this pair'):
        build('checkpoints/value-c01vm')


@needs_nets
def test_a_seat_on_another_plan_net_gets_no_turn_net():
    bot = cd.make_closer_planner('checkpoints/value-c02v', random.Random(0), 'float64', 'C')
    bot.net.inner = SimpleNamespace(meta={'npz_sha256': 'other'})
    with pytest.raises(ValueError, match='another plan net'):
        tn.attach(bot)


@needs_nets
@needs_kernel
def test_the_turn_nets_precision_and_kernel_are_attested(monkeypatch):
    bot = cd.make_closer_planner(C02V, random.Random(0), 'float32', 'R23')
    assert bot.turn_net_identity() == {'npz_sha256': tn.PAIR[tn.TURN][1], 'dtype': 'float32', 'kernel': 'accelerate'}
    assert cd.make_closer_planner(C02V, random.Random(0), 'float64', 'R23').turn_net_identity()['dtype'] == 'float64'
    monkeypatch.setattr(tn, '_turn_net', lambda _dtype, arm, real=tn._turn_net: real('float64', arm))
    with pytest.raises(ValueError, match='the turn net runs'):
        tn.attach(cd.make_closer_planner(C02V, random.Random(0), 'float32', 'C'), attested=True)


# ------------------------------------------------------------------------------------------------ the robber after a 7
class _Planner:
    def __init__(self, game):
        self.game, self.net = game, self

    def _world(self, view):
        return self.game.clone()

    def _victims(self, game, seat, tile):
        occupied = game.occupied()
        return sorted({occupied[v] for v in game.board.tiles[tile].vertices if v in occupied and occupied[v] != seat
                       and sum(game.players[occupied[v]].resources.values()) > 0})

    @contextmanager
    def asking(self, moments):
        assert moments == {self.game.current: tp.ACT}
        yield self


def robber_positions(seeds):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    for seed in seeds:
        game, rng = Game.new(list('abcd'), seed), random.Random(seed)
        for _ in range(400):
            if game.winner is not None:
                break
            view = Observation.from_game(game, game.current)
            acts = view.legal_actions(game.current)
            if view.phase in ('robber', 'steal') and len(acts) > 1:
                yield game, view
            busy = [a for a in acts if a['type'] != 'end_turn']
            game.apply(game.current, rng.choice(busy if busy and rng.random() < .8 else acts))


def value(world, seat):
    """A made-up score of one outcome: any function of the hex and our hand will do."""
    return (hash((world.robber_tile, tuple(world.players[seat].resources.values()))) % 997) / 997


def test_the_robber_takes_the_best_choice_and_keeps_denial(monkeypatch):
    from scripts import value_heuristics_r16 as vh
    checked = limited = steals = 0
    for game, view in robber_positions(range(6)):
        seat, planner = game.current, _Planner(game)
        monkeypatch.setattr(vh, 'probs', lambda _p, pairs, seat=seat: [value(w, seat) for w, s in pairs if s == seat])
        options = tn.robber_options(planner, view, seat)
        assert all(abs(sum(w for w, _ in worlds) - 1) < 1e-9 for *_, worlds in options)
        score = {(t, v): sum(p * value(w, seat) for p, w in worlds) for t, v, worlds in options}
        action = tn.robber_action(planner, view, seat, frozenset())
        assert action in view.actions
        pick = action.get('tile', game.robber_tile)
        assert max(s for (t, v), s in score.items() if t == pick and action.get('victim', v) == v) == max(score.values())
        steals += action['type'] == 'steal'
        for rival in set(range(4)) - {seat}:
            kept = tn.denying(view, options, frozenset({rival}))
            homes = {*view.players[rival].settlements, *view.players[rival].cities}
            hits = [o[1] == rival or bool(homes & set(view.board.tiles[o[0]].vertices)) for o in options]
            assert kept == ([o for o, hit in zip(options, hits) if hit] if any(hits) else options)
            limited += len(kept) < len(options)
        checked += 1
    assert checked > 10 and limited and steals


# ------------------------------------------------------------------------------------------------ the exact game
@needs_nets
def test_with_the_plan_net_in_both_places_it_is_release_22_but_for_the_robber(tmp_path, monkeypatch):
    """The plan net's weights as the turn net, blind to the moment: offers and replies come out as in Release 22. Also the
    division of labour over a whole game: the turn net sees only turns in progress, the plan net only ends of turns."""
    from tiles_value_v3 import TilesValueNetV3
    phase, offer = tp.columns()
    opened = [*phase.values(), *range(offer.start, offer.stop)]
    with np.load(ROOT / f'{C02V}.npz') as z:
        w = {k: z[k] for k in z.files}
    x = w['parity_x'].copy()
    x[:, w['sd'] < 1e-3] = w['mean'][w['sd'] < 1e-3]
    w['parity_x'], w['parity_logit'] = x, TilesValueNetV3(str(ROOT / C02V), dtype='float64').logits(x)
    glob = w['w:glob.weight'].copy()
    glob[:, [int(np.flatnonzero(w['gidx'] == c)[0]) for c in opened]] = 0
    w['w:glob.weight'] = glob
    w['sd'] = w['sd'].copy()
    w['sd'][opened] = 1
    np.savez(tmp_path / 'blind.npz', **w)
    raw = (tmp_path / 'blind.npz').read_bytes()
    meta = json.dumps({'encoder': 'v3', 'npz_sha256': hashlib.sha256(raw).hexdigest()}).encode()
    blind = TilesValueNetV3('blind', dtype='float64', _meta_bytes=meta, _npz_bytes=raw)
    monkeypatch.setattr(tn, '_turn_net', lambda _dtype, _arm: blind)
    monkeypatch.setattr(tn, 'robber_action', lambda planner, view, seat, threats: planner.hand_rule)
    keep = cd.CloserDCMixin.choose

    def remembering(self, view, seat):
        self.hand_rule = keep(self, view, seat)
        return self.hand_rule
    monkeypatch.setattr(cd.CloserDCMixin, 'choose', remembering)
    seen, real = {'turn': set(), 'plan': set()}, TilesValueNetV3.logits

    def spy(self, rows):
        for row in np.asarray(rows):
            seen['turn' if self is blind else 'plan'].add(tuple(p for p, c in phase.items() if row[c]))
        return real(self, rows)
    want = cd.play(C02V, 28499200, 'float64', 'C')[0]
    monkeypatch.setattr(TilesValueNetV3, 'logits', spy)
    got, bots = cd.play(C02V, 28499200, 'float64', 'R23')
    assert got == want and seen == {'turn': {tp.ACT, tp.WAIT}, 'plan': {tp.END}}
    assert sum(b.robber_stats['robber'] for b in bots) > 0 == sum(b.robber_stats['robber_changed'] for b in bots)


@needs_nets
def test_it_plays_the_games_the_screens_admission_sealed():
    """The first of the eight qualification games of #663 (arm gs-trades-robber); all eight are in the release PR."""
    assert cd.play(C02V, 33090960, 'float64', 'R23')[0] == SEALED


SEALED = '34373ea388560b6e2e50e6138b1498dc021fee49f5923015cc6e5045f1e5e110'
