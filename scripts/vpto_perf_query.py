"""Compare #502 with and without setup reuse, isolated to the owning seat."""
from functools import lru_cache
from scripts import vpto_perf_stack as stack
from scripts.vpto_perf_rotation import ReuseSetup


@lru_cache(maxsize=4)
def reused(cls):
    return type("Reused", (ReuseSetup, cls), {})


def spec(role, fast):
    return f"plugin:scripts.vpto_perf_query:{role if fast else 'control_' + role}:{stack.STEM}"


def planner(role, seed, fast):
    bot = stack.planner(role, seed, True)
    if fast:
        bot.__class__ = reused(type(bot))
    from catan_ai import _tiles_accel as native
    for net in (bot.net, bot.setup_net):
        if net._native_mod.forward_f32 is not native.forward_global_f32:
            raise ValueError('unexpected candidate starting kernel')
        # Compact is private to this planner and model. Never edit the cached extension.
        net._native_mod.forward_f32 = native.forward_query_f32
    return bot


def runtime(role, fast):
    return stack.observed_identity(planner(role, 0, fast))


def seat(role, fast, *, client, color, seed, arg):
    if arg != stack.STEM:
        raise ValueError(arg)

    def factory(derived_seed):
        return planner(role, derived_seed, fast)

    factory(0)
    return stack.policy_seat(stack.R14_POLICY, client=client, color=color, seed=seed, counting=True, factory=factory)


def vp(**kwargs):
    return seat('vp', True, **kwargs)


def vpto(**kwargs):
    return seat('vpto', True, **kwargs)


def control_vp(**kwargs):
    return seat('vp', False, **kwargs)


def control_vpto(**kwargs):
    return seat('vpto', False, **kwargs)


def measure(screen, rotation, fast, cache):
    """Charge each arm for all work including replay hashing and cache teardown."""
    from contextlib import nullcontext
    import time
    from scripts import vpto_perf_bench as bench
    from scripts.vpto_perf_rotation import RotationCache

    seed = screen['smoke']['seed']
    start, cpu = time.perf_counter(), time.process_time()
    if fast:
        if rotation == 0:
            cache = RotationCache(seed)
        before = cache.hits, cache.rows
    with (cache.active(seed) if fast else nullcontext()), stack.observe_game() as reports:
        item = bench.screen(screen, rotation, False)
    item['observed'] = [reports]
    item['reuse'] = [0, 0]
    if fast:
        item['reuse'] = [cache.hits - before[0], cache.rows - before[1]]
        if rotation == 3:
            cache.entries.clear()
            cache = None
    item['cpu'] = time.process_time() - cpu
    item['wall'] = time.perf_counter() - start
    return item, cache
