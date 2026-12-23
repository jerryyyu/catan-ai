"""Offline only. Combine #517's fast planner with #519's native feature extension.

Keep features in float64 through the offer patches. Both model kernels stay
float32. No registration, global replacement or changes to checkpoint caches.
"""
from contextlib import contextmanager
from enum import Enum


class Build(Enum):
    """Opt in with build_dir=Build.CHECKOUT in an isolated, fixed checkout.

    Both encoders key their fast path by object identity. Keep the original
    Path objects so repeated row and board lookups avoid filesystem walks.
    Never move builds or change symlinks during a run.
    """
    CHECKOUT = 'checkout'


def _directory(requested, encoder, *, setup=False):
    if requested is not Build.CHECKOUT:
        return requested / 'setup' if setup else requested
    path = encoder.DEFAULT_BUILD
    if str(path.resolve()) != encoder._DEFAULT_BUILD_KEY or str(path) != encoder._DEFAULT_BUILD_KEY:
        raise ValueError('checkout build path must be stable and symlink-free')
    return path


def make_native_planner(arg, rng, *, build_dir, verify=False, record_eager=False):
    """Use verify=True for differential testing only, never for timing."""
    from scripts.value_swap_seat import _v3
    from scripts.vpto_perf_v3 import make_fast_planner
    from tools.openhex import v3_accel
    from tools.openhex.v3_accel import extend_v3, load_library

    build_dir = _directory(build_dir, v3_accel)

    bot = make_fast_planner(arg, rng, record_eager=record_eager)
    serving = bot.net
    base = _v3().V3ServingNet
    if type(serving) is not base or serving.view is not None:
        raise TypeError('expected a fresh v3 serving wrapper')
    load_library(build_dir)

    class NativeRows:
        def __init__(self, reference):
            self.reference = reference

        @property
        def ctx(self):
            """Expose the current seat's context to search recorders without caching it."""
            return self.reference.ctx

        def __call__(self, rows):
            out = extend_v3(rows, self.reference.ctx, dtype='float64', build_dir=build_dir)
            if verify:
                expected = self.reference(rows)
                if (out.shape != expected.shape or out.dtype != expected.dtype
                        or out.tobytes() != expected.tobytes()):
                    raise ValueError('native v3 feature mismatch')
            return out

    class NativeServing(base):
        def bind(self, view):
            self.rows = None
            try:
                super().bind(view)
            except Exception:
                self.view = None
                raise
            self.rows = NativeRows(self.rows)

        @contextmanager
        def seat_rows(self, seat):
            # Let v3 own context rotation, private-field stripping and restoration.
            with super().seat_rows(seat):
                self.rows = NativeRows(self.rows)
                yield self

    # bind_planner's choose closure holds this exact object.
    serving.__class__ = NativeServing
    return bot


def make_setup_planner(arg, rng, *, build_dir, verify=False, reuse_p1=False, rotations=None, record_eager=False):
    """Add native setup rows and global P1 on a fresh offline v3 planner.

    By default preserve per-decision P1 batch boundaries. With reuse_p1,
    carry only the preceding settlement rollout menus into its paired road. The placement value
    input stays float64 until after the v3 features have been computed.
    """
    bot = make_native_planner(arg, rng, build_dir=build_dir, verify=verify, record_eager=record_eager)
    return _placement(bot, build_dir, reuse_p1, rotations, v3=True)


def make_v2_opponent(rng, *, build_dir, rotations=None):
    from copy import copy
    from scripts import value_swap_seat as vs
    from scripts.vpto_perf_picker import accelerated_class
    from scripts.vpto_perf_v3 import global_forward

    bot = vs.make_planner('checkpoints/value-t15c', rng, base=vs.FACTORY_BASES['make_r16_vp_to_seat'])
    bot.__class__ = accelerated_class(type(bot))
    value = copy(bot.net)
    if value is bot.net:
        raise TypeError('cannot isolate value model')
    bot.net = global_forward(value)
    return _placement(bot, build_dir, False, rotations, v3=False)


class PlacementRotations:
    """Serial four-rotation scope. Only reuse complete deterministic lookaheads."""
    def __init__(self):
        self.entries = {}
        self.hits = self.calls = 0

    def resolve(self, bot, view, seat, v3, params, compute):
        import pickle
        from copy import deepcopy

        if seat != view.seat or self.calls >= 64:
            raise ValueError('wrong observer or exhausted four-rotation scope')
        self.calls += 1
        world = bot._world(view)
        world.setup_index = view.setup_index
        world.pending_setup_vertex = view.pending_setup_vertex
        legal = view.legal_actions(seat)
        nets = (bot.setup_net, bot.net.inner if v3 else bot.net)
        identity = tuple((n.meta['npz_sha256'], n.dtype_name, n._native_mod.forward_global_f32) for n in nets)
        ctx = bot.net.rows.reference.ctx if v3 else None
        key = (seat, params, identity, ctx, pickle.dumps((world, legal), protocol=5))
        if key in self.entries:
            self.hits += 1
            action = deepcopy(self.entries[key])
            diag = {}
        else:
            action, diag = compute()
        if action not in legal:
            raise ValueError('illegal setup decision')
        self.entries[key] = deepcopy(action)
        return action, diag


def _placement(bot, build_dir, reuse_p1, rotations, *, v3):
    from copy import copy

    import numpy as np
    from catan_ai.arena_tiles import attest
    from scripts import value_placement as vp
    from scripts.vpto_perf_v3 import global_forward
    from tools.openhex import fast_encode
    from tools.openhex.fast_encode import fast_choose_setup, load_library

    setup_dir = _directory(build_dir, fast_encode, setup=True)

    if reuse_p1 and rotations is not None:
        raise ValueError('rotation reuse needs independent per-decision batches')
    if not bot.VPLACE or type(bot).choose is not vp.ValuePlacementMixin.choose:
        raise TypeError('unexpected setup dispatcher')
    # fast_encode uses dtype for the v2 rows feeding the serving wrapper.
    if v3 and np.dtype(getattr(bot.net, 'dtype', np.float64)) != np.float64:
        raise ValueError('expected float64 before v3 extension')
    p1 = copy(bot.setup_net)
    if p1 is bot.setup_net:
        raise TypeError('cannot isolate P1')
    bot.setup_net = global_forward(p1)
    load_library(setup_dir)
    original = bot.choose
    pending = None
    bot.p1_rollout_rows = 0

    def choose(view, seat):
        nonlocal pending
        prior, pending = pending, None
        if view.phase not in vp.SETUP:
            return original(view, seat)
        # bind_planner captures the original choose method. Bind explicitly
        # on this path and keep the served move for RNG and flip counters.
        if v3:
            bot.net.bind(view)
        served = super(vp.ValuePlacementMixin, bot).choose(view, seat)
        cache = None
        if reuse_p1:
            if bot.setup_net is not p1 or seat != view.seat:
                raise ValueError('P1 model or observer changed')
            if view.phase == 'setup_settlement':
                cache = {}
            elif prior and prior[0] == (seat, view.setup_index, view.pending_setup_vertex, view.board):
                cache = prior[1]

        def compute():
            return fast_choose_setup(
                bot, view, seat, k_top=vp.K, n_rollouts=vp.N, tau=vp.TAU,
                m_support=vp.M, build_dir=setup_dir, persistent_cache=cache)

        if rotations is None:
            action, diag = compute()
        else:
            action, diag = rotations.resolve(bot, view, seat, v3, (vp.K, vp.N, vp.TAU, vp.M), compute)
        bot.p1_rollout_rows += diag.get('p1_rows', 0)
        if reuse_p1 and view.phase == 'setup_settlement':
            pending = (seat, view.setup_index, action['vertex'], view.board), cache
        stats = bot._vp_state()
        kind = 'settlement' if view.phase == 'setup_settlement' else 'road'
        stats[kind + 's'] += 1
        stats[kind + '_flips'] += action != served
        return action

    bot.choose = choose
    return attest(bot)


def make_trade_planner(arg, rng, *, build_dir, verify=False, reuse_p1=False, rotations=None, record_eager=False):
    """Reuse one complete ranking within a seat-game on identical model inputs.

    record_eager=True retains the original prior computation for recorded labels.
    Keep it separate from lazy seats and native joint scoring.

    A rejected offer can change counted hands. Snapshot the entire projected
    player state including hand iteration order, never the private game or a
    reference to mutable hands. Board and v3 root context are immutable. The
    serving model, picker and offer rules are fixed for this planner's life.
    """
    import pickle
    import time
    from copy import deepcopy
    from types import SimpleNamespace

    from scripts.vpto_perf_v3 import ranked

    bot = make_setup_planner(arg, rng, build_dir=build_dir, verify=verify, reuse_p1=reuse_p1,
                             rotations=rotations, record_eager=record_eager)
    net = bot.net
    previous = result = None
    bot.rank_hits = 0

    def ranked_offers(view, seat):
        nonlocal previous, result
        if view is not net.view or seat != view.seat or bot.VH != 'to':
            raise ValueError('expected the bound VP+TO observer')
        started = time.perf_counter()
        world = bot._world(view)
        key = (seat, world.board, world.turn, world.robber_tile, world.longest_road_holder,
               world.largest_army_holder, net.rows.reference.ctx, pickle.dumps(world.players, protocol=5))
        if previous == key:
            offers = deepcopy(result)
            bot.rank_hits += 1
        else:
            # ranked consumes only these three planner attributes. Keep its
            # exact candidate order, batching, sigmoid and tie breaking.
            snapshot = SimpleNamespace(net=net, _gives=bot._gives, _world=lambda _: world)
            offers = ranked(snapshot, view, seat)
            result = deepcopy(offers)
            previous = key
        if verify and offers != ranked(bot, view, seat):
            raise ValueError('offer ranking mismatch')
        stats = bot._vh_state()
        stats['offer_calls'] += 1
        stats['ms'].append(1000 * (time.perf_counter() - started))
        return offers

    # The caller still filters previous offers and owns all trade bookkeeping.
    bot.ranked_offers = ranked_offers
    return bot
