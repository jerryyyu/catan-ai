"""Compare #355's mean with its two components on shared native plan menus."""

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time

from scripts import joint_plan_panel as base
from scripts.joint_native_critic import NativeCritic, critic, first, polished

ARMS = ("t12s", "zero", "mean")
PAIRS = (("mean", "t12s"), ("mean", "zero"))
DESIGN = dict(
    base.DESIGN,
    start=15850000,
    eligibility="actor win or actions handoff",
    multiplicity=len(PAIRS),
    critics=list(ARMS),
    blend="equal actor probabilities",
)
SPEC = base.SPEC.with_name("joint-172-mean-complete.json")


def declaration():
    raw = SPEC.read_bytes()
    if json.loads(raw) != dict(DESIGN, seeds=[DESIGN["start"], DESIGN["seeds_per_panel"]]):
        raise ValueError("mean panel declaration mismatch")
    return hashlib.sha256(raw).hexdigest()


def probability(z):
    if not math.isfinite(z) and z != math.inf:
        raise ValueError("bad score")
    t = math.exp(-abs(z))
    return 1 / (1 + t) if z >= 0 else t / (1 + t)


def choose_plans(control, zero):
    plans = [row[0] for row in control]
    if plans != [row[0] for row in zero]:
        raise ValueError("different menus")
    if not plans:
        return None
    mean = []
    for (_, a, _), (_, b, _) in zip(control, zero, strict=True):
        if (a == math.inf) != (b == math.inf):
            raise ValueError("inconsistent forced win")
        mean.append(math.inf if a == math.inf else (probability(a) + probability(b)) / 2)
    scores = ([r[1] for r in control], [r[1] for r in zero], mean)
    picks = {arm: plans[max(range(len(plans)), key=s.__getitem__)] for arm, s in zip(ARMS, scores, strict=True)}
    return picks if any(first(p) != first(picks["t12s"]) for p in picks.values()) else None


def complete_picks(control, zero, seat):
    """Filter only the comparison, using the two actor-visible replay worlds."""

    def complete(world):
        return world.winner == seat or (
            world.winner is None
            and world.current == seat
            and world.phase == "actions"
            and {"type": "end_turn"} in world.legal_actions(seat)
        )

    left, right = [], []
    for a, b in zip(control, zero, strict=True):
        if a[0] != b[0] or complete(a[2]) != complete(b[2]):
            raise ValueError("different menus or handoff eligibility")
        if complete(a[2]):
            left.append(a)
            right.append(b)
    if not any(not row[0] for row in left):
        raise ValueError("missing immediate handoff")
    return choose_plans(left, right)


class MeanProbe(NativeCritic):
    observing = False
    fork = None

    def _score_sequences(self, view, seat, seqs, base_world=None):
        if not (self.observing and self.fork is None and self.prior is not None and base_world is not None):
            return super()._score_sequences(view, seat, seqs, base_world)
        start = time.perf_counter()
        rows = super()._score_sequences(view, seat, seqs, base_world)
        mid = time.perf_counter()
        zero = polished.score(critic(), replace(view, setup_index=0), seqs, base_world, view.events)
        self.fork = complete_picks(rows, zero, seat)
        self.timings.append((mid - start, time.perf_counter() - mid, len(rows)))
        return rows


def cluster(seed):
    timings = []
    row = base.cluster(seed, MeanProbe, ARMS, DESIGN["first_turn"], timings)
    row["timings"] = timings
    return row


def summary(rows):
    result = base.summary(rows, DESIGN, PAIRS, ARMS)
    samples = [sample for row in rows for sample in row["timings"]]
    if not samples or any(not math.isfinite(v) or v < 0 for sample in samples for v in sample):
        raise ValueError("missing or invalid probe timings")
    control, extra, plans = map(sum, zip(*samples, strict=True))
    result.update(
        advance=all(t["passed"] for t in result["tests"].values()),
        timings=dict(menus=len(samples), plans=plans, t12s_seconds=control, additional_seconds=extra),
    )
    return result


if __name__ == "__main__":
    base.run(
        Path(sys.argv[1]), int(sys.argv[2]), design=DESIGN, declare=declaration, simulate=cluster, summarize=summary
    )
