"""Experimental Catan readout policies using the production turn planner."""

from functools import lru_cache
import hashlib
from io import BytesIO
from pathlib import Path

import torch

from .purchase_scoring import PVSearchTilesBuyFixPlanner
from .unified_planner import AcceptanceOfferPlanner
from .unified_readout import (POLICY_WIDTHS, UnifiedReadout, best_plan, candidate_batch, history_ids,
                              predict, weights_identity)


@lru_cache(maxsize=2)
def load_readout(path, sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError('unified readout weights changed during loading')
    with torch.random.fork_rng(devices=[]):
        model = UnifiedReadout()
    model.load_state_dict(torch.load(BytesIO(raw), map_location='cpu', weights_only=True))
    return model.eval()


class UnifiedReadoutPlanner(PVSearchTilesBuyFixPlanner):
    def __init__(self, policy, rng=None):
        AcceptanceOfferPlanner.__init__(self, rng)
        self.K = POLICY_WIDTHS[policy]
        identity = weights_identity()
        self.readout = load_readout(identity['path'], identity['sha256'])

    def _pick(self, view, seat):
        root, rows, options = candidate_batch(self, view, seat, self.K)
        if not options:
            return None
        history = history_ids(view.events, seat)
        return best_plan(options, predict(self.readout, root, history, rows))
