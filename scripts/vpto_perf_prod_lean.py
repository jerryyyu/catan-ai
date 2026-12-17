"""Offline R13/R14 native-only lazy picker. No policy registration or live hooks."""
from dataclasses import replace
from functools import lru_cache
import math
import random

from scripts.joint_beam import predictable
from scripts.joint_inputs import BoardEncoder
from tools.openhex import u158_accel as native


def decisive(scored, cap):
    """Same continuation tie protection as vpto_perf_picker, without importing torch."""
    if not scored:
        return True
    best, peak, _ = max(scored, key=lambda row: row[1])
    margin = math.ulp(abs(peak) + cap)
    move = native._first_action(best)
    for path, value, _ in scored:
        if native._first_action(path) != move:
            if not value < peak - cap:
                return False
        elif value != peak and not value < peak - margin:
            return False
    return True


_NativePlanner = native.accel_serving_planner_class()


class LeanPlanner(_NativePlanner):
    _context = None
    prior_calls = beam_calls = 0

    def _pick(self, view, seat, fixed=True):
        if not fixed or not self.ranking or not self.enabled:
            return super()._pick(view, seat, fixed)
        if self._context is not None:
            raise RuntimeError('reentrant lazy picker')
        history = view.events if self.read_history is None else self.read_history()
        self._context = replace(view, events=history)
        self._board_encoder = BoardEncoder()
        try:
            # Skip only the eager prior. The normal picker still calls our
            # _argmax twice, once plain and once after applying road bias.
            return super(_NativePlanner, self)._pick(view, seat, fixed)
        finally:
            self._context = self.prior = None
            self._board_encoder = BoardEncoder()

    def _extend(self, view, base):
        if self._context is None:
            return super()._extend(view, base)
        return native._union_paths(view, base, self._context.events, self, self._beam_scores,
                                   self.cfg['width'], self.cfg['depth'])

    def _beam_scores(self, obs, moves):
        if self._context is not None and not any(map(predictable, moves)):
            buys = sum(m['type'] == 'buy_development' for m in moves)
            if not buys or (buys == 1 and len(moves) <= self.cfg['width']):
                return [0.] * len(moves)
        self.beam_calls += 1
        return super()._beam_scores(obs, moves)

    def _argmax(self, scored):
        if self._context is not None and self.prior is None and not decisive(scored, self.cfg['max_penalty']):
            self.prior_calls += 1
            moves = self._context.actions
            self.prior = moves, self._prior_scores(self._context, moves)
        return super()._argmax(scored)

    def admission_identity(self):
        return dict(super().admission_identity(), picker='offline-native-lazy-v1')


@lru_cache(maxsize=1)
def _r14():
    from catan_ai.devcard_planner import compose
    return compose(LeanPlanner, 'D1+D2')


def seat(name, seed, *, build_dir=native.DEFAULT_BUILD):
    """Use the derived policy seed (Bridge.factory supplies this on the ladder)."""
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    if name not in ('planner_hybrid_158k', 'planner_hybrid_158k_d12'):
        raise ValueError('expected R13 or R14')
    select_parameter_checkpoint()
    model = native.AccelJointModel.from_release(native.PRIMARY, build_dir=build_dir)
    if not model.has_accelerate:
        raise RuntimeError('expected Accelerate')
    cls = _r14() if name.endswith('_d12') else LeanPlanner
    bot = cls(random.Random(seed), model, native.PICKER.copy())
    bot.joint_sha256 = model.digest
    return bot
