"""Offline #388 label diagnostic only. See #172 comment 7672177328."""

from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np

from scripts import joint_pilot_labels as pilot

t = pilot.t
LABELS = "de70981a991f0721e315d0e008c1ac2f36366ec62cb49e5e154ed1ab9e690602"
CAPTURE = "f33a79939b3edd5865b8b7e68767f45b1d39984228a5fb445256ccfeb886b6eb"
PLAN = dict(seed=172391, draws=4000, floor=1e-12, use="exploratory label diagnostic, reused DEV")
ARMS = ("normalized", "actor", "lineup")


def game(side, job):
    meta = side["input"]
    if any(meta[k] != v for k, v in job.items()) or len(side["rows"]) != meta["ends"]:
        raise ValueError("assignment")
    probs, seats, labels = [], [], []
    for row in side["rows"]:
        actor = row["actor"]
        w = row["winner_relative"]
        if actor not in range(4) or w not in range(4):
            raise ValueError("seat")
        pattern = [job["pattern"][(actor + j - job["rotation"]) % 4] for j in range(4)]
        if pattern[0] != row["policy"]:
            raise ValueError("driver")
        seats.append([p == "H" for p in pattern])
        labels.append(w)
        probs.append(row["values"])
    v = np.asarray(probs, dtype=float)
    if (
        v.shape != (meta["ends"], 4)
        or not v.size
        or not np.isfinite(v).all()
        or v.min() < 0
        or v.max() > 1
        or np.any(v.sum(1) <= 0)
    ):
        raise ValueError("invalid probabilities")
    return v / v.sum(1, keepdims=True), np.asarray(seats, dtype=float), np.asarray(labels)


def boards(folder, role):
    if role not in ("train", "dev"):
        raise ValueError("split")
    pins = t.pinned(folder / "DONE.json", LABELS)
    if pins["capture"] != CAPTURE:
        raise ValueError("capture")
    for i in range(32):
        k = f"shard-{i:02d}"
        files = t.pinned(folder / k / "shard.json", pins["shards"][k])["files"]
        jobs = pilot.expected(i)
        if set(files) != set(jobs):
            raise ValueError("missing games")
        groups = defaultdict(list)
        for name, job in jobs.items():
            if job["role"] == role:
                groups[job["pattern"], job["seed"]].append(game(t.pinned(folder / k / name, files[name]), job))
        for key, group in sorted(groups.items()):
            if len(group) != 4:
                raise ValueError("rotation")
            yield key, tuple(np.concatenate(x) for x in zip(*group, strict=True))


def adjust(q, h, beta):
    scale = np.exp(beta[1] * h)
    scale[:, 0] *= np.exp(beta[0])
    p = q * scale
    return p / p.sum(1, keepdims=True)


def fit(q, h, y, lineup):
    # Newton updates for two binary indicators. Hessian is their within-row covariance.
    beta = np.zeros(2)
    n = 2 if lineup else 1
    target = np.array([(y == 0).mean(), h[np.arange(len(y)), y].mean()])
    for _ in range(30):
        p = adjust(q, h, beta)
        a, b = p[:, 0], (p * h).sum(1)
        gradient = (np.array([a.mean(), b.mean()]) - target)[:n]
        if abs(gradient).max() < 1e-9:
            return beta
        cross = (a * (h[:, 0] - b)).mean()
        cov = np.array([[(a * (1 - a)).mean(), cross], [cross, (b * (1 - b)).mean()]])
        beta[:n] -= np.linalg.solve(cov[:n, :n], gradient).clip(-1, 1)
    raise ValueError("nonconvergence")


def totals(data, params):
    q, h, y = data
    p = np.stack([adjust(q, h, beta) for beta in params])
    loss = -np.log(p[:, np.arange(len(y)), y].clip(PLAN["floor"]))
    brier = (p[:, :, 0] - (y == 0)) ** 2
    return np.r_[len(y), h[:, 0].sum(), loss.sum(1), brier.sum(1), (brier * h[:, 0]).sum(1)]


def compare(groups):
    rng = np.random.default_rng(PLAN["seed"])
    sample = np.zeros((PLAN["draws"], 5))
    total = np.zeros(11)
    for pattern in sorted(groups):
        rows = np.asarray(groups[pattern])
        total += rows.sum(0)
        for start in range(0, len(sample), 64):
            block = sample[start : start + 64]
            indices = rng.integers(len(rows), size=(len(block), len(rows)))
            block += rows[indices, :5].sum(1)
    if total[1] <= 0 or not np.isfinite(total).all():
        raise ValueError("missing hybrid or nonfinite panel")
    gains = (sample[:, 2:4] - sample[:, 4:5]) / sample[:, :1]
    ci = np.quantile(gains, [0.025, 0.975], axis=0).T
    metrics = {
        k: dict(nll=total[2 + i] / total[0], brier=total[5 + i] / total[0], hybrid_brier=total[8 + i] / total[1])
        for i, k in enumerate(ARMS)
    }
    passed = bool(ci[:, 0].min() > 0 and total[10] < total[8] and total[7] <= total[5])
    return dict(
        metrics=metrics,
        ends=int(total[0]),
        hybrid=int(total[1]),
        nll_gain_ci95=dict(zip(ARMS[:2], ci.tolist(), strict=True)),
        justify_student_test=passed,
    )


def run(folder, out):
    start = time.monotonic()
    source = t.source_revision()
    if source["dirty"] or not source["head"] or t.BACKEND != "cython":
        raise ValueError("require clean Cython")
    out.mkdir()
    train = dict(boards(folder, "train"))
    if len(train) != 1536 or sum(len(x[2]) for x in train.values()) != 403960:
        raise ValueError("TRAIN coverage")
    ids = {s for _, s in train}
    x = tuple(np.concatenate(a) for a in zip(*train.values(), strict=True))
    params = [np.zeros(2), fit(*x, False), fit(*x, True)]
    del train, x
    groups = defaultdict(list)
    for (p, s), data in boards(folder, "dev"):
        if s in ids:
            raise ValueError("duplicate board")
        ids.add(s)
        groups[p].append(totals(data, params))
    report = compare(groups)
    if (
        len(ids) != 2048
        or report["ends"] != 133755
        or source != t.source_revision()
        or t.sha256(folder / "DONE.json") != LABELS
    ):
        raise ValueError("coverage or source")
    t.write(
        out / "DONE.json",
        dict(
            source=source,
            labels=LABELS,
            plan=PLAN,
            backend=t.BACKEND,
            params=np.asarray(params).tolist(),
            report=report,
            seconds=time.monotonic() - start,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
