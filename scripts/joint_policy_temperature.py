"""Matched temperature and weight ablation on #348's reused conditional DEV panel."""

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_policy_distill as d

BASE = "0847e463c307774b2d73a6b1d88721fdd1de6c7884d37cda8bd14384aa1149f3"
EXTRA = {"T1_w10": (1, 0.1), "T1_w50": (1, 0.5), "T4_w10": (4, 0.1)}
DRAWS = 12000
ALPHA = 0.05


def reproduce(base, report):
    for key in ("train", "dev", "targets", "parent", "menu", "torch", "config", "columns", "backend"):
        if base[key] != json.loads(json.dumps(report[key])):
            raise ValueError(f"changed {key}")
    for arm in ("parent", "hard", "mixed"):
        if not np.array_equal(base["scores"][arm], report["scores"][arm]):
            raise ValueError(f"control drift in {arm}")


def analyze(scores):
    hard = scores["hard"]
    for arm in ("parent", "mixed", *EXTRA):
        a = scores[arm]
        if a.shape != hard.shape or not np.array_equal(a[:, 0], hard[:, 0]):
            raise ValueError("unmatched games")
    if (hard[:, 0] <= 0).any() or not np.isfinite(list(scores.values())).all():
        raise ValueError("invalid scores")
    # Sample whole games with shared draws across arms. Estimate decision-weighted accuracy.
    rows = np.column_stack([hard[:, 0], *[scores[k][:, 1] - hard[:, 1] for k in EXTRA]])
    rng = np.random.default_rng(d.CONFIG["seed"])
    gains = []
    for _ in range(DRAWS // 40):
        batch = rows[rng.integers(len(rows), size=(40, len(rows)))].sum(1)
        gains.append(batch[:, 1:] / batch[:, :1])
    tail = ALPHA / (2 * len(EXTRA))
    limits = np.quantile(np.vstack(gains), [tail, 1 - tail], axis=0)
    h = hard.sum(0)
    results = {}
    for i, key in enumerate(EXTRA):
        m = scores[key].sum(0)
        gain = float((m[1] - h[1]) / h[0])
        lo, hi = limits[:, i].tolist()
        results[key] = dict(
            gain=gain,
            simultaneous_ci=[lo, hi],
            advance=bool(gain >= 0.005 and lo > 0 and m[3] <= h[3] and m[1] >= scores["parent"][:, 1].sum()),
        )
    return results


def run(root, receipt, menu, prior, out):
    start = time.monotonic()
    torch.set_num_interop_threads(1)
    base = d.pinned(prior, BASE)
    report, scores = d.measure(root, receipt, base["targets"], menu, out, EXTRA)
    reproduce(base, report)
    results = analyze(scores)
    d.pinned(prior, BASE)
    if d.fit.source_revision() != report["source"]:
        raise ValueError("changed source")
    report.update(
        prior=BASE,
        arms={"mixed": (4, 0.5), **EXTRA},
        comparisons=results,
        draws=DRAWS,
        family_alpha=ALPHA,
        use="exploratory reused DEV only",
        elapsed_s=time.monotonic() - start,
    )
    path = out / "DONE.json"
    d.fit.publish(path, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(d.fit.sha256(path), results)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
