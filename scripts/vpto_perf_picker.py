"""Opt-in OpenHex research picker. Use only in separately qualified screen plugins."""
from dataclasses import replace
from functools import lru_cache
import math

import torch

from scripts.joint_inputs import BoardEncoder, joint_inputs
from scripts.joint_picker_speed import irrelevant
from scripts.joint_rank import ServingPlanner, first, screened_context
from scripts.joint_union import UnionPlanner, union_paths
from scripts.vpto_perf import OfferMixin


def decisive(scored, cap):
    """Skip the prior only if both the first action and its followed continuation are stable."""
    if not scored:
        return True
    best, peak, _ = max(scored, key=lambda row: row[1])
    # A shared penalty can round an earlier, slightly worse continuation up to a tie.
    # Each subtraction rounds by at most half an ulp at the larger endpoint magnitude.
    margin = math.ulp(abs(peak) + cap)
    move = first(best)
    for path, value, _ in scored:
        if first(path) != move:
            if not value < peak - cap:
                return False
        elif value != peak and not value < peak - margin:
            return False
    return True


class LazyPicker(ServingPlanner):
    context = None
    tokens = None

    def scores(self, view, moves, root):
        data = joint_inputs(screened_context(view), candidates=moves, encoder=self.encoder)
        if not root or self.tokens is None:
            graph = torch.from_numpy(data['graph']).unsqueeze(0)
            tokens = self.model.encode(graph, torch.tensor([data['history']]))
            if root:
                self.tokens = tokens
        else:
            tokens = self.tokens
        actions = torch.tensor([data['actions']])
        mask = torch.ones(actions.shape[:2], dtype=torch.bool)
        return self.model.policy_logits(tokens, actions, mask).log_softmax(-1)[0].tolist()

    @torch.inference_mode()
    def _pick(self, view, seat, fixed=True):
        if not fixed or not self.ranking or not self.enabled:
            return super()._pick(view, seat, fixed)
        if self.model.training or self.context is not None or next(self.model.parameters()).device.type != 'cpu':
            raise ValueError('requires non-reentrant CPU inference')
        self.encoder = BoardEncoder()
        self.context = replace(view, events=view.events if self.read_history is None else self.read_history())
        try:
            return UnionPlanner._pick(self, view, seat, fixed)
        finally:
            self.prior = self.tokens = self.context = self.encoder = None

    def _extend(self, view, base):
        if self.context is None:
            return super()._extend(view, base)
        width = self.cfg['width']

        def rank(obs, moves, root=False):
            if irrelevant(moves, width):
                return [0.] * len(moves)
            return self.scores(obs, moves, root)

        return union_paths(view, base, self.context.events, self, rank, width, self.cfg['depth'],
                           initial=lambda moves: rank(self.context, moves, True))

    def _argmax(self, scored):
        # The caller discards the returned score in both the plain and road-biased picks.
        if self.context is not None and self.prior is None and not decisive(scored, self.cfg['max_penalty']):
            moves = self.context.actions
            self.prior = moves, self.scores(self.context, moves, True)
        return super()._argmax(scored)


@lru_cache(maxsize=8)
def accelerated_class(base):
    # Insert lazy scoring directly before ServingPlanner. Keep the dev-card
    # mixin ahead of it so memoization and its extra sequences still run.
    if not issubclass(base, ServingPlanner):
        raise TypeError('unexpected planner')
    return type('OfflineVPTO', (OfferMixin, base, LazyPicker), {})
