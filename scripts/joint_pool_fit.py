"""Frozen all-node readout comparison on #384 data. See #172 comment 7671961165."""

from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catan_ai.unified_graph_features import GLOBAL, PLAYER_START, VERTEX_START, EDGE_START
from scripts import joint_yield_fit as prior

PLAN = dict(
    prior.PLAN,
    seed=172383,
    minimum=0.002,
    scale="absolute Brier reduction",
    hidden=128,
    extra="hex/vertex/edge means and all four relative player tokens",
)


def pool(model, graph, history):
    tokens = model.encode(graph, history)
    extra = torch.cat(
        [
            tokens[:, :VERTEX_START].mean(1),
            tokens[:, VERTEX_START:EDGE_START].mean(1),
            tokens[:, EDGE_START:PLAYER_START].mean(1),
            tokens[:, PLAYER_START:GLOBAL].flatten(1),
        ],
        1,
    )
    return tokens[:, GLOBAL], extra


class Residual(nn.Module):
    def __init__(self, parent):
        super().__init__()
        self.linear = deepcopy(parent).requires_grad_(True)
        self.network = nn.Sequential(
            nn.Linear(8 * parent.in_features, PLAN["hidden"]), nn.GELU(), nn.Linear(PLAN["hidden"], 4)
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.pooled = False

    def forward(self, x, extra):
        features = extra if self.pooled else torch.zeros_like(extra)
        return self.linear(x) + self.network(torch.cat([x, features], 1))


def make_heads(parent):
    root = Residual(parent)
    pooled = deepcopy(root)
    pooled.pooled = True
    return nn.ModuleDict(dict(ordinary=prior.Readout(parent, False), root=root, pooled=pooled))


def fit(parent, data):
    return prior.fit(parent, data, heads=make_heads(parent))


def compare(scores, labels, points, counts):
    if sum(counts) != len(labels) or min(counts) < 1 or not (points >= 7).any():
        raise ValueError("invalid game boundaries or empty late panel")
    metrics, sums = {}, {}
    for key in ("parent", "ordinary", "root", "pooled"):
        z = scores[key].double()
        if z.shape != (len(labels), 4) or not z.isfinite().all():
            raise ValueError("invalid scores")
        b = (z.softmax(1)[:, 0] - (labels == 0).double()).square()
        sums[key] = np.add.reduceat(b.numpy(), np.cumsum([0, *counts[:-1]]))
        metrics[key] = dict(
            brier=b.mean().item(), late=b[points >= 7].mean().item(), nll=F.cross_entropy(z, labels).item()
        )
    draws = np.random.default_rng(PLAN["seed"]).integers(len(counts), size=(PLAN["draws"], len(counts)))
    denom = np.asarray(counts)[draws].sum(1)
    bounds = {}
    for k in ("ordinary", "root"):
        delta = sums[k] - sums["pooled"]
        bounds[k] = np.quantile(delta[draws].sum(1) / denom, [0.025, 0.975]).tolist()
    a, b = metrics["ordinary"], metrics["pooled"]
    gain = a["brier"] - b["brier"]
    passed = gain >= PLAN["minimum"] and bounds["ordinary"][0] > 0 and b["late"] <= a["late"] and b["nll"] <= a["nll"]
    return dict(
        metrics=metrics,
        late_rows=int((points >= 7).sum()),
        gain=gain,
        intervals=bounds,
        replicate=passed,
        token_gain_supported=passed and bounds["root"][0] > 0,
    )


if __name__ == "__main__":
    prior.run(*map(Path, sys.argv[1:]), pool=pool, fit_heads=fit, evaluate=compare, experiment=PLAN)
