"""Exploratory lineup contrasts on reused #393 DEV, with paired board resampling."""

from collections import defaultdict
import numpy as np

from scripts import joint_pilot_labels as pilot

ARMS = ("pure_outcome", "pure_distilled", "mixed_outcome", "mixed_distilled")
CONTRASTS = (
    "mixed_gain_outcome",
    "mixed_gain_distilled",
    "teacher_gain_pure",
    "teacher_gain_mixed",
    "extra_teacher_gain_mixed",
)
SEED = 172394
DRAWS = 4000


def observe(record, meta, predict):
    if meta["role"] != "dev":
        raise ValueError("TRAIN in evaluation")
    steps = pilot.t.command(record, meta["seed"], meta["rotation"], meta["pattern"])["ends"]
    actors = np.array([s["actor"] for s in steps])
    n = len(steps)
    if not n or n != meta["ends"] or actors.tolist() != [a for _, a in record["ends"]]:
        raise ValueError("handoff alignment")
    scores = predict(steps)
    if set(scores) != set(ARMS):
        raise ValueError("missing arm")
    probs = np.array([scores[k] for k in ARMS], dtype=float)
    if (
        probs.shape != (4, n, 4)
        or not np.isfinite(probs).all()
        or probs.min() < 0
        or probs.max() > 1
        or not np.allclose(probs.sum(2), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("invalid prediction")
    winner = (record["game"]["winner_position"] - actors) % 4
    brier = (probs[:, :, 0] - (winner == 0)) ** 2
    nll = -np.log(np.maximum(probs[:, np.arange(n), winner], 1e-12))
    return np.r_[n, brier.sum(1), nll.sum(1)]


def contrasts(rows):
    a, b, c, d = np.moveaxis(rows.reshape(-1, 2, 4), 2, 0)
    return np.stack((a - c, b - d, a - b, c - d, (c - d) - (a - b)), axis=-1)


def summary(boards):
    groups = defaultdict(list)
    for pattern, seed in sorted(boards):
        groups[pattern].append(boards[pattern, seed])
    if not groups:
        raise ValueError("empty panel")
    rng = np.random.default_rng(SEED)
    draws = np.zeros((DRAWS, 9))
    for group in groups.values():
        a = np.asarray(group)
        for i in range(0, DRAWS, 64):
            batch = draws[i : i + 64]
            batch += a[rng.integers(len(a), size=(len(batch), len(a)))].sum(1)
    total = np.sum(list(boards.values()), axis=0)
    means = total[1:] / total[0]
    delta = contrasts(means)[0]
    bounds = np.quantile(contrasts(draws[:, 1:] / draws[:, :1]), [0.025, 0.975], axis=0)
    result = dict(boards=len(boards), ends=int(total[0]))
    for i, key in enumerate(("actor_brier", "four_seat_nll")):
        result[key] = dict(
            loss=dict(zip(ARMS, means.reshape(2, 4)[i].tolist(), strict=True)),
            gains={k: dict(delta=float(delta[i, j]), ci95=bounds[:, i, j].tolist()) for j, k in enumerate(CONTRASTS)},
        )
    return result


def evaluate(folder, pin, control, receipt, predict):
    shards, _ = pilot.archive(folder, pin, control, receipt)
    boards = {}
    seen = set()
    for i in range(32):
        key = f"shard-{i:02d}"
        files = pilot.manifest(folder / key, i, shards[key])
        for name, job in pilot.expected(i).items():
            if job["role"] != "dev":
                continue
            s, r, p = job["seed"], job["rotation"], job["pattern"]
            if (s, r) in seen:
                raise ValueError("duplicate game")
            seen.add((s, r))
            meta = files[name]
            record = pilot.t.pinned(folder / key / name, meta["sha256"])
            boards[p, s] = boards.get((p, s), 0) + observe(record, meta, predict)
    if (
        len(seen) != 2048
        or len(boards) != 512
        or any((s, r) not in seen for _, s in boards for r in range(4))
        or pilot.t.sha256(folder / "DONE.json") != pin
    ):
        raise ValueError("incomplete or changed panel")
    return dict(
        capture=pin,
        seed=SEED,
        draws=DRAWS,
        games=len(seen),
        all=summary(boards),
        by_lineup={p: summary({k: v for k, v in boards.items() if k[0] == p}) for p in sorted({k[0] for k in boards})},
        board_totals={str(s): dict(pattern=p, totals=v.tolist()) for (p, s), v in boards.items()},
    )
