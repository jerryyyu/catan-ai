"""Offline v3 full-prior planner with native setup and offer rows.

Construct one per seat and game, then attach search_record.install.
No arena factory or changes to the declared data producer.
"""
from functools import lru_cache

from scripts.vpto_perf_record_priors import _FullPrior


@lru_cache(maxsize=8)
def _compose(base):
    from scripts.vpto_perf_picker import LazyPicker

    if not issubclass(base, LazyPicker) or base.scores is not LazyPicker.scores:
        raise TypeError('expected a lazy v3 picker with pick-local root tokens')

    class NativeRecord(_FullPrior, base):
        def admission_identity(self):
            return {**super().admission_identity(), 'offline_record_rows': 'native-v3-setup-trade-v1'}

    return NativeRecord


def make_native_record_planner(arg, rng, *, build_dir, verify=False):
    """Keep the complete root prior, even when the winning move is decisive."""
    from catan_ai.arena_tiles import attest
    from scripts.vpto_perf_v3_rows import make_trade_planner

    bot = make_trade_planner(arg, rng, build_dir=build_dir, verify=verify, record_eager=False)
    bot.__class__ = _compose(type(bot))
    return attest(bot)
