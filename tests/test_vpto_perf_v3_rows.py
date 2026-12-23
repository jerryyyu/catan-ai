"""Local integration test with the native v3 build and pinned checkpoints."""
from pathlib import Path
import random

import pytest

np = pytest.importorskip('numpy')


def test_native_decision_and_nested_seats(tmp_path, monkeypatch):
    from catan_ai.engine import BACKEND
    if BACKEND != 'cython' or not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local Cython and t16v3')
    pytest.importorskip('tools.openhex.v3_accel')
    from catan_ai.arena_tiles import identity
    from catan_ai.encoding import encode_world
    from scripts.vpto_perf_v3 import make_fast_planner, ranked
    from scripts.vpto_perf_v3_rows import make_native_planner
    from test_vpto_perf_v3 import _offers, _inject
    from itertools import islice
    cases = [(g.clone(copy_rng=True, copy_events=True), s, v, w)
             for g, s, v, _, w, _ in islice(_offers([31], 30, 1), 3)]

    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    stem = 'checkpoints/value-t16v3'
    ref = make_fast_planner(stem, random.Random(0))
    opt = make_native_planner(stem, random.Random(0), build_dir=tmp_path, verify=True)
    assert identity(ref) == identity(opt)
    for bot in (ref, opt):
        for net in (bot.net.inner, bot.setup_net):
            assert net.dtype == np.float32 and net._native_mod.HAS_ACCELERATE
    with pytest.raises(RuntimeError):
        with opt.net.seat_rows(1):
            pass
    count = 0
    for game, seat, view, world in cases:
        for bot in (ref, opt):
            bot.net.bind(view)
        assert ranked(ref, view, seat) == ranked(opt, view, seat)
        fake = _inject(view, seat, random.Random(11))
        opt.net.bind(fake)
        assert ranked(opt, fake, seat) == ranked(ref, view, seat)
        opt.net.bind(view)
        root = opt.net.rows
        for other in range(4):
            rows = np.asarray([encode_world(world, other)], dtype=np.float64)
            with opt.net.seat_rows(other), ref.net.seat_rows(other):
                outer = opt.net.rows
                assert outer.ctx == ref.net.rows.ctx
                assert outer(rows).tobytes() == ref.net.rows(rows).tobytes()
                assert opt.net.logits(rows).tobytes() == ref.net.logits(rows).tobytes()
                with pytest.raises(ArithmeticError), opt.net.seat_rows(seat):
                    raise ArithmeticError
                assert opt.net.rows is outer
            assert opt.net.rows is root
        action = opt.choose(view, seat)
        assert action == ref.choose(view, seat)
        game.clone().apply(seat, action)
        count += 1
    assert count == 3


def test_setup_batches_and_bookkeeping(tmp_path, monkeypatch):
    import hashlib
    from catan_ai.engine import BACKEND, Game
    if BACKEND != 'cython' or not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local Cython and t16v3')
    pytest.importorskip('tools.openhex.v3_accel')
    pytest.importorskip('tools.openhex.fast_encode')
    from catan_ai.observation import Observation
    from scripts.vpto_perf_v3_rows import make_native_planner, make_setup_planner

    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    stem = 'checkpoints/value-t16v3'

    def capture(net, dtype, dest):
        original = net.logits

        def logits(rows):
            a = np.asarray(rows, dtype=dtype)
            result = original(rows)
            dest.append((a.shape, hashlib.sha256(a.tobytes()).digest(), result.tobytes()))
            return result
        monkeypatch.setattr(net, 'logits', logits)

    def team(make):
        bots = [make(stem, random.Random(i), build_dir=tmp_path, verify=True) for i in range(4)]
        return bots

    def record(bots):
        calls = []
        seen = set()
        for bot in bots:
            capture(bot.net.inner, np.float64, calls)
            if id(bot.setup_net) not in seen:
                capture(bot.setup_net, np.float32, calls)
                seen.add(id(bot.setup_net))
        return calls

    refs, opts = team(make_native_planner), team(make_setup_planner)
    expected, actual = record(refs), record(opts)
    game = Game.new(list('abcd'), 31)
    for _ in range(16):
        s = game.current
        ref, opt = refs[s], opts[s]
        assert ref.setup_net is not opt.setup_net
        view = Observation.for_policy(game, s, ref)
        action = ref.choose(view, s)
        assert opt.choose(view, s) == action
        assert actual == expected
        assert opt.rng.getstate() == ref.rng.getstate()
        assert opt._vp_state() == ref._vp_state()
        game.apply(s, action)
    assert any(shape[1] == 1797 for shape, _, _ in actual)
    assert any(shape[1] == 1324 for shape, _, _ in actual)


def test_extension_fails_closed_and_restores_after_error(monkeypatch, tmp_path):
    """Exercise the adapter even without native dependencies or weight files."""
    from contextlib import contextmanager
    import sys
    from types import SimpleNamespace

    from scripts import value_swap_seat, vpto_perf_v3
    from scripts.vpto_perf_v3_rows import make_native_planner

    class Rows:
        def __init__(self, seat):
            self.ctx = seat

        def __call__(self, rows):
            return rows + self.ctx

    class Serving:
        view = rows = None

        def bind(self, view):
            self.view = view
            self.rows = Rows(view.seat)

        @contextmanager
        def seat_rows(self, seat):
            saved = self.rows
            try:
                self.rows = Rows(seat)
                yield self
            finally:
                self.rows = saved

    def extend(rows, ctx, *, dtype, build_dir):
        assert dtype == 'float64' and build_dir == tmp_path
        return rows + ctx + int(ctx == 2)

    backend = SimpleNamespace(load_library=lambda path: None, extend_v3=extend)
    monkeypatch.setitem(sys.modules, 'tools.openhex.v3_accel', backend)
    monkeypatch.setattr(value_swap_seat, '_v3', lambda: SimpleNamespace(V3ServingNet=Serving))
    original = Serving()
    monkeypatch.setattr(vpto_perf_v3, 'make_fast_planner', lambda *_, **kw: SimpleNamespace(net=original))
    net = make_native_planner('fixture', random.Random(1), build_dir=tmp_path, verify=True).net
    assert net is original
    net.bind(SimpleNamespace(seat=1))
    assert net.rows.ctx == 1
    x = np.zeros((1, 1))
    with pytest.raises(ValueError, match='feature mismatch'), net.seat_rows(2):
        assert net.rows.ctx == 2
        net.rows(x)
    assert net.rows(x).item() == 1
    assert net.rows.ctx == 1
    with pytest.raises(AttributeError):
        net.bind(object())
    assert net.rows is None and net.view is None


def test_trade_key_and_offer_bookkeeping(tmp_path, monkeypatch):
    from dataclasses import replace
    from catan_ai.engine import BACKEND, Resource
    if BACKEND != 'cython' or not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local Cython and t16v3')
    pytest.importorskip('tools.openhex.v3_accel')
    pytest.importorskip('tools.openhex.fast_encode')
    from scripts.vpto_perf_v3_rows import make_trade_planner
    from scripts.vpto_perf_v3 import ranked
    from test_vpto_perf_v3 import _offers, _inject

    bot = None
    for _, s, view, _, _, _ in _offers([31], 50, 1):
        if bot is None:
            with monkeypatch.context() as env:
                env.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
                bot = make_trade_planner('checkpoints/value-t16v3', random.Random(0),
                                         build_dir=tmp_path, verify=True)
        bot.net.bind(view)
        expected = ranked(bot, view, s)
        if len(expected) >= 2:
            break
    else:
        pytest.fail('no multi-offer fixture')
    first = bot.ranked_offers(view, s)
    assert first == expected
    first[0][1]['give'].clear()
    fake = _inject(view, s, random.Random(5))
    bot.net.bind(fake)
    assert bot.ranked_offers(fake, s) == expected
    assert bot.rank_hits == 1
    bot.net.bind(view)
    end = {'type': 'end_turn'}
    assert bot._end_of_turn_offer(view, s, end) == expected[0][1]
    assert bot._end_of_turn_offer(view, s, end) == expected[1][1]
    assert bot.rank_hits == 3 and bot._vh_state()['offer_calls'] == 4
    players = list(view.players)
    hand = players[s].resources.copy()
    hand[next(iter(Resource))] += 1
    players[s] = replace(players[s], resources=hand)
    changed = replace(view, players=tuple(players))
    bot.net.bind(changed)
    assert bot.ranked_offers(changed, s) == ranked(bot, changed, s)
    assert bot.rank_hits == 3
    bot.net.bind(replace(changed, played_development=not changed.played_development))
    bot.ranked_offers(bot.net.view, s)
    assert bot.rank_hits == 3


def test_paired_road_reuses_exact_menu_logits(tmp_path, monkeypatch):
    from catan_ai.engine import BACKEND, Game
    if BACKEND != 'cython' or not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local Cython and t16v3')
    pytest.importorskip('tools.openhex.v3_accel')
    fe = pytest.importorskip('tools.openhex.fast_encode')
    from catan_ai.observation import Observation
    from scripts.vpto_perf_v3_rows import make_trade_planner

    settle = fe.FastSetupRollouts._settle
    trace = []

    def observed(self, games):
        menus = settle(self, games)
        trace.append([(legal, np.asarray(logits, dtype=np.float64).tobytes()) for legal, logits in menus])
        return menus

    monkeypatch.setattr(fe.FastSetupRollouts, '_settle', observed)
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    teams = [[make_trade_planner('checkpoints/value-t16v3', random.Random(i),
                                 build_dir=tmp_path, reuse_p1=reuse) for i in range(4)]
             for reuse in (False, True)]
    game = Game.new(list('abcd'), 31)
    for _ in range(16):
        s = game.current
        a, b = [team[s] for team in teams]
        view = Observation.for_policy(game, s, a)
        trace.clear()
        move = a.choose(view, s)
        expected = trace.copy()
        trace.clear()
        assert b.choose(view, s) == move
        assert trace == expected
        assert a.rng.getstate() == b.rng.getstate() and a._vp_state() == b._vp_state()
        game.apply(s, move)
    before, after = [sum(bot.p1_rollout_rows for bot in team) for team in teams]
    print('P1 rows', before, after)
    assert after < before


def test_v3_rotation_key_and_counter_parity(tmp_path, monkeypatch):
    from catan_ai.engine import BACKEND, Game
    if BACKEND != 'cython' or not Path('checkpoints/value-t16v3.npz').exists():
        pytest.skip('requires local Cython and t16v3')
    pytest.importorskip('tools.openhex.v3_accel')
    pytest.importorskip('tools.openhex.fast_encode')
    from catan_ai.observation import Observation
    from scripts.vpto_perf_v3_rows import PlacementRotations, make_trade_planner, make_v2_opponent
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    memo = PlacementRotations()
    game = Game.new(list('abcd'), 31)
    s = game.current
    for v3 in (True, False):
        def build(cache, use_v3=v3):
            rng = random.Random(42)
            if use_v3:
                return make_trade_planner('checkpoints/value-t16v3', rng, build_dir=tmp_path, rotations=cache)
            return make_v2_opponent(rng, build_dir=tmp_path, rotations=cache)
        ref, first, hit = [build(cache) for cache in (None, memo, memo)]
        view = Observation.for_policy(game, s, ref)
        assert ref.choose(view, s) == first.choose(view, s) == hit.choose(view, s)
        assert ref._vp_state() == first._vp_state() == hit._vp_state()
        assert ref.rng.getstate() == first.rng.getstate() == hit.rng.getstate()
        assert ref.p1_rollout_rows == first.p1_rollout_rows > 0
        assert hit.p1_rollout_rows == 0
    assert memo.calls == 4 and memo.hits == 2


def test_rotation_isolation_without_checkpoints():
    """Every changed decision input forces a fresh lookahead, even on a legal hit."""
    from types import SimpleNamespace as Obj
    from scripts.vpto_perf_v3_rows import PlacementRotations

    def model(name):
        return Obj(meta={'npz_sha256': name}, dtype_name='float32',
                   _native_mod=Obj(forward_global_f32=object()))

    memo = PlacementRotations()
    ctx = Obj(ctx=(0, 1))
    net = Obj(inner=model('value'), rows=Obj(reference=ctx))
    bot = Obj(setup_net=model('setup'), net=net, _world=lambda v: Obj(board=v.board))
    menu = [{'vertex': 1}, {'vertex': 2}]
    view = Obj(seat=0, board=1, setup_index=0, pending_setup_vertex=None,
               legal_actions=lambda seat: menu)

    def resolve(params=(8, 6, .2, 12)):
        def compute():
            return dict(menu[0]), {'p1_rows': 10}
        return memo.resolve(bot, view, view.seat, True, params, compute)

    action, diag = resolve()
    assert diag['p1_rows'] == 10
    action['vertex'] = 2
    assert resolve() == (menu[0], {})
    menu.reverse()
    assert resolve()[0] == menu[0]
    for obj, field, value in (
        (view, 'seat', 1), (view, 'board', 2), (view, 'setup_index', 1),
        (view, 'pending_setup_vertex', 3), (ctx, 'ctx', (1, 0)),
        (net.inner._native_mod, 'forward_global_f32', object()),
        (bot.setup_net, 'dtype_name', 'float64'),
    ):
        setattr(obj, field, value)
        assert resolve()[1]['p1_rows'] == 10
    for n in (net.inner, bot.setup_net):
        n.meta['npz_sha256'] += '-other'
        assert resolve()[1]['p1_rows'] == 10
    assert resolve((8, 7, .2, 12))[1]['p1_rows'] == 10
    assert memo.hits == 1
    with pytest.raises(ValueError, match='observer'):
        memo.resolve(bot, view, 0, True, (), None)
    with pytest.raises(ValueError, match='illegal'):
        memo.resolve(bot, view, 1, True, (), lambda: ({'vertex': 99}, {}))
    while memo.calls < 64:
        resolve()
    with pytest.raises(ValueError, match='exhausted'):
        resolve()


def test_record_eager_keeps_scoring_and_v3_offers():
    pytest.importorskip('torch')
    from scripts.joint_rank import ServingPlanner
    from scripts.vpto_perf_picker import LazyPicker
    from scripts.vpto_perf_v3 import OfferMixinV3, fast_class

    class Base(ServingPlanner):
        def admission_identity(self):
            return {'base': True}

    lazy = fast_class(Base)
    eager = fast_class(Base, record_eager=True)
    assert issubclass(lazy, LazyPicker) and not issubclass(eager, LazyPicker)
    for name in ('_pick', '_extend', '_argmax'):
        assert getattr(eager, name) is getattr(Base, name)
    assert eager.ranked_offers is lazy.ranked_offers is OfferMixinV3.ranked_offers
    for cls, mode in ((lazy, 'lazy'), (eager, 'eager')):
        assert object.__new__(cls).admission_identity() == {
            'base': True, 'offline_vpto': f'{mode}-offer-v3-global-v1'}
    with pytest.raises(TypeError, match='original eager'):
        fast_class(lazy, record_eager=True)


@pytest.mark.parametrize('setup', [False, True])
def test_checkout_build_identity_and_redirect(tmp_path, setup):
    from types import SimpleNamespace
    from scripts.vpto_perf_v3_rows import Build, _directory
    target = tmp_path.resolve() / 'native'
    encoder = SimpleNamespace(DEFAULT_BUILD=target, _DEFAULT_BUILD_KEY=str(target))
    assert _directory(Build.CHECKOUT, encoder, setup=setup) is target
    # An explicitly supplied path never opts into the checkout fast path.
    custom = Path(str(target))
    assert _directory(custom, encoder, setup=setup) is not target
    assert _directory(custom, encoder, setup=setup) == (custom / 'setup' if setup else custom)
    target.symlink_to(tmp_path.resolve(), target_is_directory=True)
    with pytest.raises(ValueError, match='stable'):
        _directory(Build.CHECKOUT, encoder, setup=setup)
