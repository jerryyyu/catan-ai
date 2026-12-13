"""Opt-in OpenHex research picker. Use only in separately qualified screen plugins."""
from dataclasses import replace

import torch

from catan_ai.tiles_value import use_tiles_dtype
from scripts.joint_inputs import BoardEncoder, joint_inputs
from scripts.joint_picker_speed import irrelevant
from scripts.joint_rank import RankedPlanner, first
from scripts.joint_union import UnionPlanner, union_paths


def decisive(scored, cap):
    if not scored:
        return True
    best, peak, _ = max(scored, key=lambda row: row[1])
    return all(first(path) == first(best) or value < peak-cap for path, value, _ in scored)


class LazyPicker(RankedPlanner):
    context = None
    tokens = None
    calls = 0

    def scores(self, view, moves, root):
        data = joint_inputs(view, candidates=moves, encoder=self.encoder)
        if not root or self.tokens is None:
            graph = torch.from_numpy(data['graph']).unsqueeze(0)
            tokens = self.model.encode(graph, torch.tensor([data['history']]))
            self.calls += 1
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
        self.context = replace(view, events=self.read_history())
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
                return [0.]*len(moves)
            return self.scores(obs, moves, root)

        return union_paths(view, base, self.context.events, self, rank, width, self.cfg['depth'],
                           initial=lambda moves: rank(self.context, moves, True))

    def _argmax(self, scored):
        # The caller discards the returned score in both the plain and road-biased picks.
        if self.context is not None and self.prior is None and not decisive(scored, self.cfg['max_penalty']):
            moves = self.context.actions
            self.prior = moves, self.scores(self.context, moves, True)
        return super()._argmax(scored)


class AcceleratedPicker(LazyPicker):
    """Fail closed when a worker lacks either accelerated P1 or T12s weights."""

    def __init__(self, rng, model, cfg, read_history):
        if not callable(read_history):
            raise ValueError('requires OpenHex history reader')
        with use_tiles_dtype('float32'):
            super().__init__(rng, model, cfg, read_history)
        for net in (self.net, self.setup_net):
            if net.dtype_name != 'float32' or net._native_engine is None:
                raise ValueError('requires float32 Accelerate for both P1 and T12s')

    def admission_identity(self):
        from scripts.trace_hash import float32_identity

        precision = float32_identity(self)
        if precision != dict(tiles_dtype='float32', setup_dtype='float32',
                             tiles_kernel='accelerate', setup_kernel='accelerate'):
            raise ValueError('accelerated picker backend changed before admission')
        return {**super().admission_identity(), 'lazy_picker': True, **precision}
