"""Eagerly validate the exact per-game planner instead of discarding a seed-zero copy."""
from scripts import vpto_perf_native_screen as native


def seat(role, *, client, color, seed, arg):
    native._calls.get()
    if arg != native.stack.STEM:
        raise ValueError('wrong checkpoint')

    def factory(derived_seed):
        return native.planner(role, derived_seed)

    driver = native.stack.policy_seat(native.stack.R14_POLICY, client=client, color=color,
                                      seed=seed, counting=True, factory=factory)
    # The counted bridge owns both seed derivation and the per-game policy cache.
    driver.bridge.policy_for(driver.game_id)
    return driver


def vp(**kwargs):
    return seat('vp', **kwargs)


def vpto(**kwargs):
    return seat('vpto', **kwargs)


def spec(role):
    return f'plugin:scripts.vpto_perf_single:{role}:{native.stack.STEM}'
