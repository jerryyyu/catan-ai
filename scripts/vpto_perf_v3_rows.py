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
