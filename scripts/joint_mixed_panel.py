"""Paired mixed DEV comparisons. Retain all handoffs and resample entire boards within lineup."""

from collections import defaultdict

import numpy as np

from scripts import joint_pilot_labels as pilot

ARMS = ("parent", "outcome", "distilled", "t12s")
SEED = 172391
DRAWS = 4000


def observations(record, meta, predict):
    """Only the filtered prediction stream crosses the scoring boundary. Outcomes come from the archive."""
    seed, r, p = meta["seed"], meta["rotation"], meta["pattern"]
    if meta["role"] != "dev":
        raise ValueError("TRAIN game in panel")
    steps = pilot.t.command(record, seed, r, p)["ends"]
    actors = np.asarray([a for _, a in record["ends"]])
    n = len(actors)
    if not n or n != meta["ends"] or [s["actor"] for s in steps] != actors.tolist():
        raise ValueError("handoff mismatch")
    scores = predict(steps)
    if set(scores) != set(ARMS):
        raise ValueError("incomplete comparison")
    relative = (record["game"]["winner_position"] - actors) % 4
    probs = []
    nll = []
    for name in ARMS:
        q = np.asarray(scores[name], dtype=float)
        shape = (n,) if name == "t12s" else (n, 4)
        if q.shape != shape or not np.isfinite(q).all() or q.min() < 0 or q.max() > 1:
            raise ValueError("invalid predictions")
        if name == "t12s":
            probs.append(q)
        else:
            if not np.allclose(q.sum(1), 1, rtol=0, atol=1e-5):
                raise ValueError("invalid probability mass")
            probs.append(q[:, 0])
            nll.append(-np.log(np.maximum(1e-12, q[np.arange(n), relative])))
    return np.column_stack(probs), np.column_stack(nll), relative == 0, np.array([p[(a - r) % 4] for a in actors])


def totals(probs, nll, y):
    """Additive board statistics, including actor calibration in ten fixed bins."""
    bins = np.minimum((probs * 10).astype(int), 9)
    counts = np.stack([np.bincount(b, minlength=10) for b in bins.T])
    residuals = np.stack([np.bincount(b, weights=q - y, minlength=10) for b, q in zip(bins.T, probs.T, strict=True)])
    return np.r_[len(y), ((probs - y[:, None]) ** 2).sum(0), nll.sum(0), counts.ravel(), residuals.ravel()]


def gains(rows):
    # Positive means lower loss under the distilled head.
    return (rows[..., [1, 2, 4, 5, 6]] - rows[..., [3, 3, 3, 7, 7]]) / rows[..., :1]


def summary(boards):
    """Each key is (lineup, seed). Keep the four rotations together on every draw."""
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for p, s in sorted(boards):
        groups[p].append(boards[p, s])
    if not groups:
        raise ValueError("empty panel")
    total = np.sum(list(boards.values()), axis=0)
    if total[0] <= 0:
        raise ValueError("empty panel")
    sampled = np.zeros((DRAWS, 8))
    for group in groups.values():
        a = np.asarray(group)[:, :8]
        for start in range(0, DRAWS, 64):
            part = sampled[start : start + 64]
            idx = rng.integers(len(a), size=(len(part), len(a)))
            part += a[idx].sum(1)
    if np.any(sampled[:, 0] <= 0):
        raise ValueError("empty bootstrap replicate")
    lo, hi = np.quantile(gains(sampled), [0.025, 0.975], axis=0)
    names = ("parent_brier", "outcome_brier", "t12s_brier", "parent_nll", "outcome_nll")
    counts = total[8:48].reshape(4, 10)
    residuals = total[48:].reshape(4, 10)
    metrics = {}
    for i, name in enumerate(ARMS):
        metrics[name] = dict(
            actor_brier=total[1 + i] / total[0],
            actor_ece=np.abs(residuals[i]).sum() / total[0],
            bin_counts=counts[i].astype(int).tolist(),
            bin_error_sums=residuals[i].tolist(),
        )
        if name != "t12s":
            metrics[name]["four_seat_nll"] = total[5 + i] / total[0]
    return dict(
        boards=len(boards),
        ends=int(total[0]),
        metrics=metrics,
        distilled_gain={k: dict(delta=v, ci95=[l, h]) for k, v, l, h in zip(names, gains(total), lo, hi, strict=True)},
    )


def evaluate(folder, pin, control, receipt, predict):
    shards, _ = pilot.archive(folder, pin, control, receipt)
    groups = defaultdict(dict)
    seen = set()
    for i in range(32):
        key = f"shard-{i:02d}"
        files = pilot.manifest(folder / key, i, shards[key])
        for name, job in pilot.expected(i).items():
            if job["role"] != "dev":
                continue
            seed, r, p = job["seed"], job["rotation"], job["pattern"]
            if (seed, r) in seen:
                raise ValueError("duplicate game")
            seen.add((seed, r))
            meta = files[name]
            record = pilot.t.pinned(folder / key / name, meta["sha256"])
            q, l, y, driver = observations(record, meta, predict)
            for k, mask in (
                ("all", slice(None)),
                ("lineup_" + p, slice(None)),
                ("driver_H", driver == "H"),
                ("driver_G", driver == "G"),
            ):
                if not len(y[mask]):
                    continue
                block = groups[k]
                block[p, seed] = block.get((p, seed), 0) + totals(q[mask], l[mask], y[mask])
    if (
        len(seen) != 2048
        or len(groups["all"]) != 512
        or any((s, r) not in seen for _, s in groups["all"] for r in range(4))
    ):
        raise ValueError("incomplete DEV")
    if pilot.t.sha256(folder / "DONE.json") != pin:
        raise ValueError("changed archive")
    return dict(capture=pin, seed=SEED, draws=DRAWS, games=len(seen), panels={k: summary(v) for k, v in groups.items()})
