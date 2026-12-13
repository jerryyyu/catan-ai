"""TRAIN-only outcome and teacher targets on identical mixed-pilot handoffs (#172)."""

import re

import numpy as np

from scripts import joint_pilot_labels as pilot

LABELS = "67539acbe7825bb3fb6e94ef55be4976e442ff02"
TEACHER_WEIGHT = 0.25


def targets(record, metadata, side):
    """Join by raw action index and relative seat. Return no observations to the model."""
    seed, rotation, pattern = (metadata[k] for k in ("seed", "rotation", "pattern"))
    game = record["game"]
    winner = game["winner_position"]
    if (
        metadata["role"] != "train"
        or side["input"] != metadata
        or (game["seed"], game["rotation"], record["pattern"]) != (seed, rotation, pattern)
        or game["truncated"]
        or winner not in range(4)
    ):
        raise ValueError("wrong training game")
    order = game["turn_order"]
    ends = [[i, order.index(c)] for i, (c, a) in enumerate(record["log"]) if a["type"] == "endTurn"]
    rows = side["rows"]
    if not ends or ends != record["ends"] or len(ends) != metadata["ends"] or len(rows) != len(ends):
        raise ValueError("missing handoff")
    for (i, actor), row in zip(ends, rows, strict=True):
        if (
            row["index"] != i
            or row["actor"] != actor
            or row["winner_relative"] != (winner - actor) % 4
            or row["policy"] != pattern[(actor - rotation) % 4]
            or not re.fullmatch("[a-f0-9]{64}", row["observation"])
        ):
            raise ValueError("misaligned target")
    if any(len(r["values"]) != 4 for r in rows):
        raise ValueError("invalid teacher values")
    v = np.asarray([r["values"] for r in rows], dtype=np.float64)
    if v.shape != (len(rows), 4) or not np.isfinite(v).all() or v.min() < 0 or v.max() > 1 or np.any(v.sum(1) <= 0):
        raise ValueError("invalid teacher values")
    # Independent sigmoid outputs. Normalize first so confidence mass cannot rescale the loss.
    q = (v / v.sum(1, keepdims=True)).astype(np.float32)
    hard = np.eye(4, dtype=np.float32)[[r["winner_relative"] for r in rows]]
    return np.asarray(ends, dtype=np.int64), hard, (1 - TEACHER_WEIGHT) * hard + TEACHER_WEIGHT * q


def training_shard(folder, labels, capture_pin, label_pin, control_pin, receipt, index):
    """Validate both receipt chains and the independent split before returning one TRAIN shard."""
    shards, teacher = pilot.archive(folder, capture_pin, control_pin, receipt)
    done = pilot.t.pinned(labels / "DONE.json", label_pin)
    if (
        done["source"] != dict(head=LABELS, dirty=False)
        or done["capture"] != capture_pin
        or done["teacher"] != teacher
        or done["control"] != control_pin
        or done["replay"] != pilot.t.REPLAY
        or done["backend"] != "cython"
        or set(done["shards"]) != set(shards)
        or index not in range(32)
    ):
        raise ValueError("wrong label archive")
    key = f"shard-{index:02d}"
    files = pilot.manifest(folder / key, index, shards[key])
    saved = pilot.t.pinned(labels / key / "shard.json", done["shards"][key])
    if saved["index"] != index or saved["input"] != shards[key] or set(saved["files"]) != set(files):
        raise ValueError("wrong label shard")
    out = {}
    for name, job in pilot.expected(index).items():
        if job["role"] != "train":
            continue
        meta = files[name]
        game = pilot.t.pinned(folder / key / name, meta["sha256"])
        side = pilot.t.pinned(labels / key / name, saved["files"][name])
        out[(job["seed"], job["rotation"])] = targets(game, meta, side)
    if len(out) != 192:
        raise ValueError("incomplete training shard")
    return out
