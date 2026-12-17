"""Offline only. Combine #517's fast planner with #519's native feature extension.

Keep features in float64 through the offer patches. Both model kernels stay
float32. No registration, global replacement or changes to checkpoint caches.
"""
from contextlib import contextmanager


def make_native_planner(arg, rng, *, build_dir, verify=False):
    """Use verify=True for differential testing only, never for timing."""
    from scripts.value_swap_seat import _v3
    from scripts.vpto_perf_v3 import make_fast_planner
    from tools.openhex.v3_accel import extend_v3, load_library

    bot = make_fast_planner(arg, rng)
    serving = bot.net
    base = _v3().V3ServingNet
    if type(serving) is not base or serving.view is not None:
        raise TypeError('expected a fresh v3 serving wrapper')
    load_library(build_dir)

    class NativeRows:
        def __init__(self, reference):
            self.reference = reference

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


def make_setup_planner(arg, rng, *, build_dir, verify=False):
    """Add native setup rows and global P1 on a fresh offline v3 planner.

    Preserve the per-decision P1 batch boundaries. The placement value
    input stays float64 until after the v3 features have been computed.
    """
    from copy import copy

    import numpy as np
    from catan_ai.arena_tiles import attest
    from scripts import value_placement as vp
    from scripts.vpto_perf_v3 import global_forward
    from tools.openhex.fast_encode import fast_choose_setup, load_library

    bot = make_native_planner(arg, rng, build_dir=build_dir, verify=verify)
    if not bot.VPLACE or type(bot).choose is not vp.ValuePlacementMixin.choose:
        raise TypeError('unexpected setup dispatcher')
    # fast_encode uses dtype for the v2 rows feeding the serving wrapper.
    if np.dtype(getattr(bot.net, 'dtype', np.float64)) != np.float64:
        raise ValueError('expected float64 before v3 extension')
    p1 = copy(bot.setup_net)
    if p1 is bot.setup_net:
        raise TypeError('cannot isolate P1')
    bot.setup_net = global_forward(p1)
    load_library(build_dir / 'setup')
    original = bot.choose

    def choose(view, seat):
        if view.phase not in vp.SETUP:
            return original(view, seat)
        # bind_planner captures the original choose method. Bind explicitly
        # on this path and keep the served move for RNG and flip counters.
        bot.net.bind(view)
        served = super(vp.ValuePlacementMixin, bot).choose(view, seat)
        action, _ = fast_choose_setup(
            bot, view, seat, k_top=vp.K, n_rollouts=vp.N, tau=vp.TAU,
            m_support=vp.M, build_dir=build_dir / 'setup')
        stats = bot._vp_state()
        kind = 'settlement' if view.phase == 'setup_settlement' else 'road'
        stats[kind + 's'] += 1
        stats[kind + '_flips'] += action != served
        return action

    bot.choose = choose
    return attest(bot)


def make_trade_planner(arg, rng, *, build_dir, verify=False):
    """Reuse one complete ranking within a seat-game on identical model inputs.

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

    bot = make_setup_planner(arg, rng, build_dir=build_dir, verify=verify)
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
