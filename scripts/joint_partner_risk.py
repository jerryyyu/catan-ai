"""Predict recipient affordability at confirmation using only public terms and beliefs."""

from contextlib import ExitStack
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from catan_ai.engine import COSTS, RESOURCES
from scripts import joint_belief as b

PLAN = dict(
    seed=172277,
    bootstrap=4000,
    parent="1866e19a64ef7483be92e048ab814ed0c89541ffab818e55fec8bc3874c718b2",
    gate="Frozen #274 DEV. Score every public acceptor, including cancellations. Require "
    "paired game 95% lower Brier gain above zero over uniform and pooled at each "
    "cost. Condition independent card draws on being able to pay. Does not model "
    "willingness, board legality, future spending or win rate.",
)
TARGETS = {k: np.array([COSTS[k].get(r, 0) for r in RESOURCES]) for k in ("settlement", "city")}


@lru_cache(maxsize=96)
def factorials(n):
    return np.array([float(math.factorial(i)) for i in range(n + 1)])


def risk(probs, n, give, ask):
    """Rows of probabilities per resource. Recipient pays ask, receives give."""
    if (
        n < sum(ask)
        or n > 95
        or np.any(ask < 0)
        or np.any(give < 0)
        or not np.all(probs > 0)
        or not np.allclose(probs.sum(1), 1)
    ):
        raise ValueError("invalid payment or distribution")
    # P(hand >= lower) is n! times the degree-n coefficient of the product
    # of five exponential series, each stripped of terms below its lower bound.
    powers = np.arange(n + 1)
    terms = probs[:, :, None] ** powers / factorials(n)

    def mass(lower):
        if sum(lower) > n:
            return np.zeros(len(probs))
        result = []
        for series in terms:
            poly = np.ones(1)
            for row, minimum in zip(series, lower, strict=True):
                poly = np.convolve(poly, row[minimum:])[: n + 1]
            result.append(poly[n - sum(lower)])
        return np.array(result)

    payable = mass(ask)
    if np.any(payable <= 0):
        raise ValueError("zero payment probability")
    out = {}
    for name, cost in TARGETS.items():
        after = ask + np.maximum(cost - give, 0)
        joint = np.maximum(after, cost)
        out[name] = np.clip((mass(after) - mass(joint)) / payable, 0, 1)
    return out


def game(data, model):
    a = data["actions"].astype(int)
    rows = np.flatnonzero((a[:, 1] == b.KINDS.index("settle")) & (a[:, 0] != b.GLOBAL))
    result = {k: np.zeros(7) for k in TARGETS}
    if len(rows):
        idx, inverse = np.unique(np.searchsorted(data["offsets"], rows, side="right") - 1, return_inverse=True)
        graph = data["graph"][idx]
        prob = b.predict(model, graph, data["history"][idx])
        sizes = np.rint(graph[:, b.PLAYER_START + 1 : b.GLOBAL, 4] * 20).astype(int)
        pooled = (prob * sizes[:, :, None]).sum(1) / sizes.sum(1).clip(min=1)[:, None]
        for pos, j in zip(rows, inverse, strict=True):
            v = a[pos, 0] - b.PLAYER_START - 1
            give, ask = a[pos, 6:11], a[pos, 11:]
            if v not in range(3) or min(sum(give), sum(ask)) <= 0:
                raise ValueError("invalid acceptor")
            pred = risk(np.stack((np.full(5, 0.2), pooled[j], prob[j, v])), int(sizes[j, v]), give, ask)
            actual = data["belief"][idx[j], v].astype(int)
            if sum(actual) != sizes[j, v] or np.any(actual < ask):
                raise ValueError("acceptor hand inconsistent with offer")
            for k, c in TARGETS.items():
                y = int(np.any(actual < c) and np.all(actual - ask + give >= c))
                result[k] += [1, y, *((pred[k] - y) ** 2), pred[k][0], pred[k][2]]
    return {k: v.tolist() for k, v in result.items()}


def summarize(games):
    draws = np.random.default_rng(PLAN["seed"]).integers(len(games), size=(PLAN["bootstrap"], len(games)))
    result = {}
    for k in TARGETS:
        a = np.array([g[k] for g in games.values()])
        s = a[draws].sum(axis=1)
        if min(s[:, 0]) <= 0 or not np.isfinite(a).all():
            raise ValueError("invalid panel")
        ci = np.quantile((s[:, 2:4] - s[:, 4:5]) / s[:, :1], [0.025, 0.975], axis=0)
        n, y, u, p, m, up, mp = a.sum(0)
        result[k] = dict(
            n=int(n),
            events=int(y),
            actual=y / n,
            uniform_mean=up / n,
            model_mean=mp / n,
            uniform=u / n,
            pooled=p / n,
            model=m / n,
            uniform_gain_ci95=ci[:, 0].tolist(),
            pooled_gain_ci95=ci[:, 1].tolist(),
            passed=bool((ci[0] > 0).all()),
        )
    return result


def run(out):
    rev = b.source_revision()
    start = time.monotonic()
    parent = Path("../catan-ai-joint-belief-172/runs/six-1.json")
    if rev["dirty"] or b.BACKEND != "cython" or b.sha256(parent) != PLAN["parent"]:
        raise ValueError("unverified inputs")
    baseline = json.loads(parent.read_bytes())
    b.refuse_existing(out)
    b.torch.set_num_threads(1)
    b.torch.manual_seed(PLAN["seed"])

    def runs(name):
        return Path(f"../catan-ai-joint-{name}-172/runs")

    with ExitStack() as stack:
        arch, entries, fit = b.verify(
            runs("mixed") / "input", runs("scale") / "scale1", runs("expand") / "expand1", runs("six") / "six1", stack
        )
        path = runs("six") / "six1" / f"epoch-{b.recipe('six')['epochs']}.pt"
        if fit != baseline["fit"] or b.sha256(path) != fit["checkpoint"]:
            raise ValueError("unexpected fit")
        model = b.JointModel(b.board_layout(), width=b.recipe("six")["width"]).eval()
        model.load_state_dict(b.torch.load(path, weights_only=True, map_location="cpu")["state_dict"])
        games = {str(s): game(b.unpack(arch[name].read(str(s))), model) for name, s in entries}
    if (
        list(games) != list(baseline["games"])
        or b.source_revision() != rev
        or b.sha256(parent) != PLAN["parent"]
        or b.sha256(path) != fit["checkpoint"]
    ):
        raise ValueError("changed inputs")
    report = dict(
        config=PLAN,
        backend=b.BACKEND,
        revision=rev,
        fit=fit,
        games=games,
        metrics=summarize(games),
        elapsed_s=time.monotonic() - start,
        truncated_seeds=[],
    )
    b.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(report["metrics"], b.sha256(out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
