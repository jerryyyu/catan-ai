"""Release 22 on a net trained on every action (scripts/r23_actions.py): same game when the net learned nothing new, the
right moment in every row, and the robber rule."""
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

from scripts import r20_closer_dc as cd, r23_actions as r23, turn_phase as tp  # noqa: E402

C02V = 'checkpoints/value-c02v'
needs_nets = pytest.mark.skipif(not all((ROOT / f).exists() for f in (f'{C02V}.npz', 'checkpoints/u158.npz')),
                                reason='needs the local value and prior exports')


@pytest.fixture
def untrained(tmp_path, monkeypatch):
    """c02v through ``td_actions.export`` after no training at all: the same function, its phase inputs opened."""
    torch = pytest.importorskip('torch')
    import joint_pv as jp
    import td_actions as td
    from scripts import value_swap_seat as seat
    phase, offer = tp.columns()
    varied = np.zeros(jp.V3_WIDTH, bool)
    varied[[*phase.values(), *range(offer.start, offer.stop)]] = True
    torch.save({'served_sha256': td.pinned(ROOT / C02V), 'net': jp.make_net(torch, str(ROOT / C02V)).state_dict(), 'varied': torch.from_numpy(varied)},
               tmp_path / 'net.pt')
    td.export(SimpleNamespace(run=tmp_path, served=str(ROOT / C02V), out=tmp_path, name='c02a', unchecked=True))
    stem = str(tmp_path / 'value-c02a')
    meta = json.loads(Path(f'{stem}.meta.json').read_text())
    import hashlib
    monkeypatch.setitem(seat.PINS_V3, stem, ('c02a', meta['npz_sha256'],
                                             hashlib.sha256(Path(f'{stem}.meta.json').read_bytes()).hexdigest(),
                                             meta['pt_sha256']))
    return stem


@needs_nets
def test_an_untrained_net_plays_release_22s_game_and_writes_true_moments(untrained, monkeypatch):
    seen, real = {}, tp.pose

    def spy(rows, code):
        seen[code] = seen.get(code, 0) + len(rows)
        return real(rows, code)
    want = cd.play(C02V, 28499200, 'float64', 'C')[0]
    monkeypatch.setattr(tp, 'pose', spy)
    got, bots = cd.play(untrained, 28499200, 'float64', 'D')
    assert got == want
    assert {tp.ACT, tp.WAIT} <= seen.keys() and all(b.actions_stats['robber'] == 0 for b in bots)


@needs_nets
def test_the_moment_matters_once_the_net_has_weights_there(untrained):
    from tiles_value_v3 import TilesValueNetV3
    net = TilesValueNetV3(untrained, dtype='float64')
    row = net.mean[None].repeat(3, 0).astype(np.float64)
    for i, code in enumerate((tp.END, tp.ACT, tp.WAIT)):
        tp.pose(row[i:i + 1], code)
    assert np.ptp(net.logits(row)) == 0                       # opened inputs, still zero weight
    from encoding_v3 import G_PHASE, PHASES, XG0
    column = [int(c) for c in net.gidx].index(XG0 + G_PHASE + PHASES.index('trade_response'))
    net.w['glob.weight'][:, column] = np.random.default_rng(0).normal(size=128)   # an equal shift would be normalized away
    net.wt['glob.weight'] = np.ascontiguousarray(net.w['glob.weight'].T)
    net._build_native_engine()
    end, act, wait = net.logits(row)
    assert abs(act - end) > 1e-6 and end == wait
    with pytest.raises(ValueError, match='never varied'):     # inputs training did not open stay refused
        row[0, XG0 + 6] = 0                                   # not rolled
        net.logits(row)


def test_posing_reaches_the_named_seats_only_and_ends():
    from contextlib import contextmanager

    class Base:
        def __init__(self):
            self.view, self.rows = SimpleNamespace(seat=0), lambda x: np.full((1, 1797), 7.)

        @contextmanager
        def seat_rows(self, seat):
            rows, self.rows = self.rows, lambda x: np.full((1, 1797), float(seat))
            try:
                yield self
            finally:
                self.rows = rows
    net = Base()
    net.__class__ = tp.posed_net_class(Base)
    phase, _ = tp.columns()
    code = lambda: tuple(p for p, c in phase.items() if net.rows(None)[0, c] == 1 and net.rows(None)[0, 0] != 1)  # noqa: E731
    plain = net.rows
    with net.posing({0: tp.ACT, 2: tp.WAIT}):
        assert code() == tp.ACT
        with net.seat_rows(2):
            assert net.rows(None)[0, 0] == 2 and code() == tp.WAIT
        with net.seat_rows(3):
            assert (net.rows(None) == 3).all()                # not named: as served
        assert code() == tp.ACT
        with pytest.raises(RuntimeError):
            with net.posing({}):
                pass
    assert net.rows is plain


class _Planner:
    """The planner surface the robber choice reads, on a real engine world."""
    from contextlib import contextmanager as _cm

    def __init__(self, game):
        self.game, self.net = game, self

    def _world(self, view):
        return self.game.clone()

    def _victims(self, game, seat, tile):
        occupied = game.occupied()
        return sorted({occupied[v] for v in game.board.tiles[tile].vertices if v in occupied and occupied[v] != seat
                       and sum(game.players[occupied[v]].resources.values()) > 0})

    @_cm
    def posing(self, codes):
        assert codes == {self.game.current: tp.ACT}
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
            if view.phase in ('robber', 'steal') and len(view.legal_actions(game.current)) > 1:
                yield game, view
            acts = view.legal_actions(game.current)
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
        options = r23.robber_options(planner, view, seat)
        legal = {a['tile'] if a['type'] == 'move_robber' else a['victim'] for a in view.actions}
        assert all(abs(sum(w for w, _ in worlds) - 1) < 1e-9 for *_, worlds in options)
        score = {(t, v): sum(p * value(w, seat) for p, w in worlds) for t, v, worlds in options}
        action = r23.robber_action(planner, view, seat, frozenset())
        assert action in view.actions
        best = max(score.values())
        pick = action.get('tile', game.robber_tile)
        assert max(s for (t, v), s in score.items() if t == pick and action.get('victim', v) == v) == best
        steals += action['type'] == 'steal'
        for rival in range(4):
            kept = r23.denying(view, options, frozenset({rival}) - {seat})
            homes = {*view.players[rival].settlements, *view.players[rival].cities}
            hits = [o[1] == rival or bool(homes & set(view.board.tiles[o[0]].vertices)) for o in options]
            if rival != seat and any(hits):
                limited += len(kept) < len(options)
                assert kept == [o for o, hit in zip(options, hits) if hit]
            else:
                assert kept == options
        checked += 1
        assert {o[0] if action['type'] == 'move_robber' else o[1] for o in options} <= legal
    assert checked > 10 and limited and steals


@needs_nets
def test_the_robber_arm_plays_whole_legal_games(untrained):
    trace, bots = cd.play(untrained, 28499201, 'float64', 'E')
    assert sum(b.actions_stats['robber'] for b in bots) > 0


def test_the_screen_separates_the_net_from_the_robber_and_cannot_run_unpinned():
    from scripts import openhex_arena as oa, value_swap_seat as seat
    from tools.openhex.arena import check_power
    config = json.loads((ROOT / 'experiments/r23-actions-gs.json').read_text())
    arms = {m['name']: m['candidate'] for m in config['matchups']}
    flags = {name: (cd.ARMS[oa._closer_arm(s)], cd.ACTION_ARMS.get(oa._closer_arm(s), ())) for name, s in arms.items()}
    rules = cd.ARMS['C']
    assert flags == {'gs-r22': (rules, ()), 'gs-net': (rules, ('phase',)), 'gs-net-robber': (rules, ('phase', 'robber'))}
    assert [(g['candidate'], g['control']) for g in config['gates']] == [('gs-net', 'gs-r22'), ('gs-net-robber', 'gs-net')]
    assert all(g['pass_probability'] >= .8 for g in check_power(config)['gates'].values())
    if 'checkpoints/value-c02a' not in seat.PINS_V3:
        assert config['status'] == 'pending-pins'
        with pytest.raises(oa.AdmissionRefused):
            oa._swap_seat(arms['gs-net'])
