"""Offline eager v3 recording with pick-local Torch encoder reuse."""
from functools import lru_cache

from scripts.joint_beam import model_scores
from scripts.joint_picker_speed import irrelevant
from scripts.joint_rank import ServingPlanner, screened_context
from scripts.vpto_perf_v3_rows import make_trade_planner


class _RecordReuse:
    offer_identity = 'eager-reuse-offer-v3-global-v1'
    _record_root = None

    def _pick(self, view, seat, fixed=True):
        if self._record_root is not None or self.model.training:
            raise ValueError('requires non-reentrant evaluation')
        if not fixed or not self.enabled or not self.ranking:
            return super()._pick(view, seat, fixed)
        self._record_root = {}
        try:
            return super()._pick(view, seat, fixed)
        finally:
            self._record_root = None

    def _prior_scores(self, context, moves):
        # Always score the entire root menu. Search records expose even unused priors.
        return model_scores(self.model, screened_context(context), moves, root_cache=self._record_root)

    def _beam_scores(self, obs, moves):
        if self._record_root is None:
            return super()._beam_scores(obs, moves)
        # Only omit ranking where the ordered continuation leaves cannot change.
        if irrelevant(moves, self.cfg['width']):
            return [0.] * len(moves)
        # model_scores rechecks model, graph and history. Recompute the action head
        # and normalization even when the filtered beam has the same root.
        return model_scores(self.model, screened_context(obs), moves, root_cache=self._record_root)


@lru_cache(maxsize=8)
def _compose(base):
    if (base._prior_scores is not ServingPlanner._prior_scores
            or base._beam_scores is not ServingPlanner._beam_scores
            or base.offer_identity != 'eager-offer-v3-global-v1'):
        raise TypeError('requires the eager v3 serving scorer')
    return type('RecordReuseV3', (_RecordReuse, base), {})


def make_record_planner(arg, rng, *, build_dir):
    """Build an offline planner before attaching any recording hooks."""
    bot = make_trade_planner(arg, rng, build_dir=build_dir, record_eager=True)
    bot.__class__ = _compose(type(bot))
    return bot
