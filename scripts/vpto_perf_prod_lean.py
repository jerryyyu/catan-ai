"""Offline R13/R14 native-only lazy picker. No policy registration or live hooks."""
from dataclasses import replace
from functools import lru_cache
import math
import random

from catan_ai.hybrid_serving import PICKER
from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner
from scripts.joint_beam import continuations, predictable
from scripts.joint_inputs import BoardEncoder
from tools.openhex import u158_accel as native


# joint_rank and joint_union import torch. Mirror their scoring and history
# conventions here and exercise both implementations in differential tests.
def _screened_context(view):
    if view.phase in ('setup_settlement', 'setup_road') or view.setup_index == 0:
        return view
    return replace(view, setup_index=0)


def _first_action(seq):
    return seq[0] if seq else {'type': 'end_turn'}


def _adjust(scored, moves, scores, cfg):
    if len(moves) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError('invalid policy scores')
    if not scored:
        return []
    priors = [scores[moves.index(_first_action(seq))] for seq, _, _ in scored]
    peak = max(priors)
    return [(seq, value - min(cfg['max_penalty'], cfg['prior_weight'] * (peak - prior)), world)
            for (seq, value, world), prior in zip(scored, priors, strict=True)]


def decisive(scored, cap):
    """Same continuation tie protection as vpto_perf_picker, without importing torch."""
    if not scored:
        return True
    best, peak, _ = max(scored, key=lambda row: row[1])
    margin = math.ulp(abs(peak) + cap)
    move = _first_action(best)
    for path, value, _ in scored:
        if _first_action(path) != move:
            if not value < peak - cap:
                return False
        elif value != peak and not value < peak - margin:
            return False
    return True


class LeanPlanner(OpenHexTunedP1T12sPlanner):
    E = T = ranking = True
    A = False
    prior = None
    _context = None
    prior_calls = beam_calls = 0

    def __init__(self, rng, model, cfg, read_history=None):
        super().__init__(rng)
        self.model = model
        self.cfg = cfg
        self.read_history = read_history
        self.enabled = True
        self._board_encoder = BoardEncoder()

    def _prior_scores(self, context, moves):
        return native.model_scores(self.model, _screened_context(context), moves, encoder=self._board_encoder)

    def _pick(self, view, seat, fixed=True):
        if not fixed or not self.ranking:
            return super()._pick(view, seat, fixed)
        if self._context is not None:
            raise RuntimeError('reentrant lazy picker')
        history = view.events if self.read_history is None else self.read_history()
        self._context = replace(view, events=history)
        self._board_encoder = BoardEncoder()
        try:
            if not self.enabled:
                self.prior = view.actions, self._prior_scores(self._context, view.actions)
            # Skip only the eager prior. The normal picker still calls our
            # _argmax twice, once plain and once after applying road bias.
            return super()._pick(view, seat, fixed)
        finally:
            self._context = self.prior = None
            self._board_encoder = BoardEncoder()

    def _openhex_sequences(self, view, seat):
        base = super()._openhex_sequences(view, seat)
        return self._extend(view, base) if self.enabled else base

    def _extend(self, view, base):
        moves = [a for a in view.actions if predictable(a) or a['type'] == 'buy_development']
        if not moves:
            return base
        if self._context is None:
            history = view.events if self.read_history is None else self.read_history()
        else:
            history = self._context.events

        def policy(obs, moves):
            return self._beam_scores(replace(obs, events=history + obs.events[len(view.events):]), moves)

        _, extra, _ = continuations(view, moves, policy(view, moves), policy, self,
                                    self.cfg['width'], self.cfg['depth'])
        result = list(base)
        for plan in extra:
            if plan and plan not in result:
                result.append(plan)
        return result

    def _beam_scores(self, obs, moves):
        if self._context is not None and not any(map(predictable, moves)):
            buys = sum(m['type'] == 'buy_development' for m in moves)
            if not buys or (buys == 1 and len(moves) <= self.cfg['width']):
                return [0.] * len(moves)
        self.beam_calls += 1
        return native.model_scores(self.model, _screened_context(obs), moves, encoder=self._board_encoder)

    def _argmax(self, scored):
        if self._context is not None and self.prior is None and not decisive(scored, self.cfg['max_penalty']):
            self.prior_calls += 1
            moves = self._context.actions
            self.prior = moves, self._prior_scores(self._context, moves)
        if self.prior is not None:
            scored = _adjust(scored, *self.prior, self.cfg)
        return super()._argmax(scored)

    def admission_identity(self):
        return dict(super().admission_identity(), picker='offline-native-lazy-v1',
                    u158_backend='accel-fp32', u158_accelerate=self.model.has_accelerate,
                    u158_binary_sha256=self.model.receipt['binary_sha256'])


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
    bot = cls(random.Random(seed), model, PICKER.copy())
    bot.joint_sha256 = model.digest
    return bot
