"""Offline #480 uniform replay only. Requires the #553 trace environment.

Pass the original compute_mask() result for this exact substep to score.
The returned logits are for masked greedy choice only. Never use these
traces for value estimation, teacher forcing, serving or opponent admission.
"""
from unittest.mock import patch
import warnings

from scripts import vpto_perf_gs_aten as aten


def _plain(mask):
    import numpy as np

    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != (286,):
        raise ValueError("expected the raw 286-action boolean mask")
    # Four queries adjust settlement, city, road and robber logits only.
    return not (mask[:180].any() or mask[187:206].any())


def build_actor(worker, policy, example):
    """Build two private actor traces. Return score(x, hidden, raw_mask) and binary SHA."""
    import torch

    if (worker.ROLL, worker.ROBBER, worker.STEAL) != (180, 187, 206):
        raise ValueError("unexpected action layout")
    reference, digest = aten.build_trace(worker, policy, example)
    captured = []

    class Actor(torch.nn.Module):
        def __init__(self, plain):
            super().__init__()
            self.net = policy.net
            self.plain = plain

        def forward(self, x, hidden):
            logits, _, state = self.net(x, hidden)
            return (captured[-1] if self.plain else logits), state

    def trace(plain):
        # Expose the affine policy output before spatial additions. Freezing
        # removes the unused branches while retaining the complete GRU update.
        with warnings.catch_warnings(), patch.object(torch, "softmax", aten._softmax), \
                patch.object(torch.nn.functional, "gelu", aten._gelu), worker._BoardAttention() as mode, \
                policy.net.policy_head.register_forward_hook(lambda mod, args, out: captured.append(out)):
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            model = torch.jit.trace(Actor(plain).eval(), example, check_trace=False)
        if mode.calls != 4 or len(captured) != 1:
            raise RuntimeError("unexpected actor trace")
        captured.clear()
        model = torch.jit.freeze(model, optimize_numerics=False)
        graph = str(model.graph)
        if graph.count("aten::linear(") != (24 if plain else 28) or any(
                graph.count("vpto_gs::" + op) != 4 for op in ("gelu", "softmax")):
            raise RuntimeError("unexpected actor graph")
        return model

    with torch.inference_mode():
        full, plain = trace(False), trace(True)
        logits, _, state = reference(*example)
        for model in (full, plain):
            y, h = model(*example)
            spans = (slice(180, 187), slice(206, None)) if model is plain else (slice(None),)
            if h.numpy().tobytes() != state.numpy().tobytes() or any(
                    y[:, span].numpy().tobytes() != logits[:, span].numpy().tobytes() for span in spans):
                raise RuntimeError("actor parity failed")

    @torch.inference_mode()
    def score(x, hidden, raw_mask):
        model = plain if _plain(raw_mask) else full
        logits, state = model(x, hidden)
        return logits.masked_fill(torch.from_numpy(~raw_mask), -torch.inf), state

    return score, digest
