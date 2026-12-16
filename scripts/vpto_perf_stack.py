"""Isolated comparator identities for the all-seat throughput qualification."""
from contextlib import contextmanager
from unittest.mock import patch
from copy import copy
from functools import lru_cache
import random

from catan_ai.arena_tiles import attest, bound_dtype, identity
from scripts import value_swap_seat as vs
from scripts.vpto_perf_picker import LazyPicker, ServingPlanner, accelerated_class
from tools.openhex.decide_counted import R14_POLICY, policy_seat

STEM = 'checkpoints/value-t15c'
FACTORIES = {'vp': 'make_r16_vplace_seat', 'vpto': 'make_r16_vp_to_seat'}


def spec(role, fast):
    module, factory = ('vpto_perf_stack', role) if fast else ('value_swap_seat', FACTORIES[role])
    return f'plugin:scripts.{module}:{factory}:{STEM}'


class Compact:
    """A per-instance dispatch adapter. The cached model and extension stay unchanged."""
    def __init__(self, native):
        if not native.HAS_ACCELERATE:
            raise ValueError('Accelerate required')
        self.forward_f32 = native.forward_global_f32


def compact(net):
    if net.dtype_name != 'float32' or net._native_engine is None:
        raise ValueError('native float32 required')
    result = copy(net)
    if result is net:
        raise ValueError('cannot isolate model')
    result._native_mod = Compact(net._native_mod)
    return result


class NativeSetup:
    """Keep the served action for RNG and flip accounting, as in ValuePlacementMixin."""

    def choose(self, view, seat):
        from scripts import value_placement as vp
        if not self.VPLACE or view.phase not in vp.SETUP:
            return super().choose(view, seat)
        from tools.openhex.fast_encode import fast_choose_setup
        served = super(vp.ValuePlacementMixin, self).choose(view, seat)
        if not hasattr(self, '_offline_setup_cache'):
            self._offline_setup_cache = {}
        from scripts.vpto_perf_setup_decision import choose
        action = choose(self, view, seat, (vp.K, vp.N, vp.TAU, vp.M), lambda: fast_choose_setup(
            self, view, seat, k_top=vp.K, n_rollouts=vp.N, tau=vp.TAU, m_support=vp.M,
            persistent_cache=self._offline_setup_cache)[0])
        stats = self._vp_state()
        kind = 'settlement' if view.phase == 'setup_settlement' else 'road'
        stats[kind + 's'] += 1
        stats[kind + '_flips'] += action != served
        return action


class StackIdentity:
    def admission_identity(self):
        return {**super().admission_identity(), 'offline_stack': self.offline_role + '-lazy-global-native-setup-v2'}


@lru_cache(maxsize=8)
def stack_class(base, role):
    if not issubclass(base, ServingPlanner):
        raise ValueError('unexpected planner')
    # VP keeps its own offer strategy. Only VP+TO gets the seat-specific offer encoder.
    from scripts.value_placement import ValuePlacementMixin
    if base.choose is not ValuePlacementMixin.choose:
        raise ValueError('unexpected setup dispatcher')
    bases = (accelerated_class(base),) if role == 'vpto' else (base, LazyPicker)
    return type('OfflineStack', (NativeSetup, StackIdentity, *bases), {'offline_role': role})


def planner(role, seed, fast):
    if bound_dtype() != 'float32' or R14_POLICY != vs.R14_BASE:
        raise ValueError('wrong binding or counted bridge')
    bot = vs.make_planner(STEM, random.Random(seed), base=vs.FACTORY_BASES[FACTORIES[role]])
    if not bot.VPLACE or (getattr(bot, 'VH', None) == 'to') != (role == 'vpto') or bot.read_history is not None:
        raise ValueError('unexpected policy')
    if fast:
        bot.net, bot.setup_net = compact(bot.net), compact(bot.setup_net)
        bot.__class__ = stack_class(type(bot), role)
    return attest(bot)


def runtime(role, fast):
    return observed_identity(planner(role, 0, fast))


def observed_identity(bot):
    if not bot.VPLACE or getattr(bot, 'VH', None) not in (None, '', 'to', False):
        raise ValueError('unexpected placement or trade policy')
    role = 'vpto' if getattr(bot, 'VH', None) == 'to' else 'vp'
    result = dict(identity(bot), role=role, joint=bot.joint_sha256,
                  mro=[cls.__module__ + '.' + cls.__qualname__ for cls in type(bot).__mro__],
                  offline_stack=bot.admission_identity().get('offline_stack'))
    for name, net in [('value', bot.net), ('setup', bot.setup_net)]:
        fn = net._native_mod.forward_f32.__name__
        result[name] = [net.meta['npz_sha256'], fn]
    return result


def seat(role, *, client, color, seed, arg):
    if arg != STEM:
        raise ValueError('unexpected model')
    def factory(derived_seed):
        return planner(role, derived_seed, True)
    factory(0)
    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=True, factory=factory)


def vp(**kwargs):
    return seat('vp', **kwargs)


def vpto(**kwargs):
    return seat('vpto', **kwargs)


@contextmanager
def observe_game():
    """Serial benchmark worker only. Observe actual choose calls, never factory warmups."""
    from tools.openhex.decide_counted import CountedPolicy
    choose = CountedPolicy.choose
    seen = {}
    reports = []

    def measured(wrapper, view, seat):
        bot = wrapper.inner
        if id(bot) not in seen:
            seen[id(bot)] = bot
            reports.append(observed_identity(bot))
        return choose(wrapper, view, seat)

    with patch.object(CountedPolicy, 'choose', measured):
        yield reports
