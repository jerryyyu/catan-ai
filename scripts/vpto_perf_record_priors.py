"""Offline v3 planner for full search labels. Install the recorder after construction.

The fast seat skips prior scoring for decisive picks. The action is unchanged
but the recorder then samples a fill or emits no prior, losing paired examples.
Leave the fast seat and all declared producers unchanged.
"""
from scripts.vpto_perf_v3 import make_fast_planner


class _FullPrior:
    def _argmax(self, scored):
        # Inside LazyPicker._pick only. Reuse root tokens and the same prior
        # for the road-biased pass. LazyPicker clears both in its finally.
        if self.context is not None and self.prior is None:
            moves = self.context.actions
            self.prior = moves, self.scores(self.context, moves, True)
        return super()._argmax(scored)

    def admission_identity(self):
        return {**super().admission_identity(), 'offline_record_prior': 'full-v1'}


def make_record_planner(arg, rng):
    """Retain the fast factory's bound float32 and native kernel checks."""
    bot = make_fast_planner(arg, rng)
    bot.__class__ = type('OfflineRecordV3', (_FullPrior, type(bot)), {})
    return bot
