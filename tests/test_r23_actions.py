"""Release 22 with a second value net for decisions inside a turn (scripts/r23_actions.py): the same game when that net
learned nothing new, which net scores what at which moment, and the robber rule."""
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
    phase, offer = tp.columns()
    varied = np.zeros(jp.V3_WIDTH, bool)
    varied[[*phase.values(), *range(offer.start, offer.stop)]] = True
    torch.save({'served_sha256': td.pinned(ROOT / C02V), 'net': jp.make_net(torch, str(ROOT / C02V)).state_dict(), 'varied': torch.from_numpy(varied)},
               tmp_path / 'net.pt')
    td.export(SimpleNamespace(run=tmp_path, served=str(ROOT / C02V), out=tmp_path, name='c02a', unchecked=True))
    use_middle(monkeypatch, tmp_path / 'value-c02a')
    return str(tmp_path / 'value-c02a')


def use_middle(monkeypatch, stem):
    import hashlib
    monkeypatch.setattr(r23, 'MIDDLE', str(stem))
    monkeypatch.setattr(r23, 'MIDDLE_PINS', tuple(hashlib.sha256(Path(f'{stem}.{k}').read_bytes()).hexdigest()
                                                  for k in ('npz', 'meta.json')))
    r23.middle_net.cache_clear()


@needs_nets
def test_an_untrained_second_net_plays_release_22s_game(untrained, monkeypatch):
    """And it is really asked: offers and replies at their true moment, with every seat's moment named; nothing else."""
    scored, real = {'middle': 0, 'c02v': 0}, {}
    want = cd.play(C02V, 28499200, 'float64', 'C')[0]
    from tiles_value_v3 import TilesValueNetV3
    middle = r23.middle_net('float64')
    phase, _ = tp.columns()
    seen = set()

    def spy(self, rows):
        x = np.asarray(rows)
        scored['middle' if self is middle else 'c02v'] += len(x)
        if self is middle:
            seen.update(tuple(p for p, c in phase.items() if row[c]) for row in x)
        else:
            assert (x[:, phase['actions']] == 1).all() and not x[:, phase['trade_response']].any()
        return real['logits'](self, rows)
    real['logits'] = TilesValueNetV3.logits
    monkeypatch.setattr(TilesValueNetV3, 'logits', spy)
    got, bots = cd.play(C02V, 28499200, 'float64', 'D')
    assert got == want
    assert seen == {tp.ACT, tp.WAIT} and scored['middle'] > 100 and scored['c02v'] > 100
    assert all(b.actions_stats['robber'] == 0 for b in bots)


@needs_nets
def test_other_weights_are_refused_as_the_second_net(untrained, monkeypatch):
    monkeypatch.setattr(r23, 'MIDDLE_PINS', ('0' * 64, r23.MIDDLE_PINS[1]))
    r23.middle_net.cache_clear()
    with pytest.raises(ValueError, match='not the pinned'):
        cd.make_closer_planner(C02V, random.Random(0), 'float64', 'D')
    r23.middle_net.cache_clear()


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
            self.inner = 'c02v'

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
    net.middle = 'mid-turn net'                            # two nets: it scores inside, and only named seats
    with net.posing({0: tp.ACT}):
        assert net.inner == 'mid-turn net'
        with pytest.raises(RuntimeError, match='no moment'):
            with net.seat_rows(1):
                pass
    assert net.inner == 'c02v' and net.rows is plain
    for wrong in ({2: tp.WAIT}, {}):                       # refused at the door: the deciding seat has no moment
        with pytest.raises(RuntimeError, match='seat 0 has no moment'):
            with net.posing(wrong):
                raise AssertionError('entered')
        assert (net.inner, net.rows, net._codes) == ('c02v', plain, None)
    with net.posing({0: tp.WAIT}):                         # and the next good call works
        assert net.inner == 'mid-turn net' and code() == tp.WAIT
    assert net.inner == 'c02v' and net.rows is plain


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
    trace, bots = cd.play(C02V, 28499201, 'float64', 'E')
    assert sum(b.actions_stats['robber'] for b in bots) > 0


@needs_nets
def test_admission_seals_the_second_nets_precision_and_kernel(untrained, monkeypatch):
    bot = cd.make_closer_planner(C02V, random.Random(0), 'float32', 'E')
    ran = bot.middle_identity()
    assert (ran['dtype'], ran['kernel']) == ('float32', 'accelerate') and ran['npz_sha256'] == r23.MIDDLE_PINS[0]
    assert cd.make_closer_planner(C02V, random.Random(0), 'float64', 'E').middle_identity()['dtype'] == 'float64'
    monkeypatch.setattr(r23, 'middle_net', lambda _dtype, real=r23.middle_net: real('float64'))
    bot = cd.make_closer_planner(C02V, random.Random(0), 'float32', 'C')
    with pytest.raises(ValueError, match='every-action net runs'):
        r23.attach(bot, ('trades',), attested=True)


def test_the_screen_names_the_seats_it_means():
    from scripts import openhex_arena as oa
    from tools.openhex.arena import check_power
    config = json.loads((ROOT / 'experiments/r23-two-nets-gs.json').read_text())
    arms = {m['name']: m['candidate'] for m in config['matchups']}
    assert {n: oa._swap_seat(s)[0] for n, s in arms.items()} == dict.fromkeys(arms, C02V)
    flags = {n: (cd.ARMS[oa._closer_arm(s)], cd.ACTION_ARMS.get(oa._closer_arm(s), ())) for n, s in arms.items()}
    rules = cd.ARMS['C']
    assert flags == {'gs-r22': (rules, ()), 'gs-trades': (rules, ('trades',)), 'gs-trades-robber': (rules, ('trades', 'robber'))}
    assert [(g['candidate'], g['control']) for g in config['gates']] == [('gs-trades', 'gs-r22'), ('gs-trades-robber', 'gs-r22')]
    assert all(g['pass_probability'] >= .8 for g in check_power(config)['gates'].values())
    q = config['tiles_qualification']
    first, n = config['seeds']
    assert q['seed'] == first + 4 * n and f'{q["seed"]}-{q["seed"] + q["games"] - 1}' in q['rule']
    assert 'on its own' in config['reading'] and 'equal wins' in config['next_stage']
    pins = config['artifacts']['value_c02m']
    assert (pins['npz_sha256'], pins['meta_sha256']) == r23.MIDDLE_PINS and pins['stem'] == r23.MIDDLE
    meta = json.loads((ROOT / f'{r23.MIDDLE}.meta.json').read_text())
    assert meta['npz_sha256'] == pins['npz_sha256'] and 'inside a turn only' in meta['role']
