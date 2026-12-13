"""Qualify batched T12s projections against the planner on sealed TRAIN handoffs."""

from dataclasses import replace
import os
from pathlib import Path
import sys
import time

import numpy as np

from catan_ai.bots import make_policy
from catan_ai.encoding import encode_world
from catan_ai.local_checkpoint import select_parameter_checkpoint
from catan_ai.tiles_value import use_tiles_dtype
from scripts import joint_pilot_labels as pilot
from scripts.joint_routing import PRODUCTION
from scripts.trace_hash import float32_identity
from tools.openhex.decide import openhex_allowed
from tools.openhex.state import reconstruct

t = pilot.t
TOL = 1e-5


def views(steps):
    boards = {}
    for step in steps:
        color, state = step["color"], step["state"]
        if color not in boards:
            boards[color] = {k: state["board"][k] for k in ("tiles", "ports")}
        game, obs, ctx = reconstruct(state, color, boards[color], decision="actions")
        obs = replace(obs, actions=openhex_allowed(obs, ctx, game))
        if (
            ctx["seat"] != step["actor"]
            or obs.seat != step["actor"]
            or obs.phase != "actions"
            or not any(a["type"] == "end_turn" for a in obs.actions)
        ):
            raise ValueError("wrong actor or handoff")
        yield obs


def probabilities(logits, n):
    x = np.asarray(logits, dtype=float)
    if x.shape != (n,) or n == 0 or not np.isfinite(x).all():
        raise ValueError("invalid T12s output")
    return np.exp(-np.logaddexp(0.0, -x))


def score(bot, steps):
    observations = list(views(steps))
    rows = [encode_world(bot._world(obs), obs.seat) for obs in observations]
    pred = probabilities(bot._logits(rows), len(observations))
    reference = []
    for obs in observations:
        ((_, logit, _),) = bot._score_sequences(obs, obs.seat, [[]])
        reference.append(logit)
    direct = probabilities(reference, len(observations))
    drift = float(np.max(np.abs(pred - direct)))
    if drift > TOL:
        raise ValueError("batched T12s drift")
    return [
        dict(
            actor=obs.seat,
            turn=obs.turn,
            public_points=obs.players[obs.seat].public_points,
            t12s=float(p),
            direct=float(q),
        )
        for obs, p, q in zip(observations, pred, direct, strict=True)
    ], drift


def planner():
    pilot.environment()
    select_parameter_checkpoint()
    with use_tiles_dtype("float32"):
        bot = make_policy(PRODUCTION, 172)
    if float32_identity(bot) != t.PRECISION or bot.admission_identity()["value_arm"] != "t12s":
        raise ValueError("wrong production identity")
    return bot


def aligned(record, rows, rotation, pattern):
    winner = record["game"]["winner_position"]
    if not rows or len(rows) != len(record["ends"]):
        raise ValueError("missing labels")
    for (index, actor), row in zip(record["ends"], rows, strict=True):
        if (index, actor, pattern[(actor - rotation) % 4], (winner - actor) % 4) != (
            row["index"],
            row["actor"],
            row["policy"],
            row["winner_relative"],
        ):
            raise ValueError("label alignment")


def run(folder, teacher, out):
    start = time.monotonic()
    rev = t.source_revision()
    jobs = t.schedule()
    source = t.pinned(folder / "DONE.json", pilot.QUAL)
    side = t.pinned(teacher / "DONE.json", pilot.SIDE)
    if (
        rev["dirty"]
        or not rev["head"]
        or source["truncated"]
        or side["capture"] != pilot.QUAL
        or set(source["files"]) != set(jobs)
        or set(side["files"]) != set(jobs)
    ):
        raise ValueError("wrong qualification")
    bot = planner()
    out.mkdir(mode=0o700)
    files = {}
    ends = 0
    maximum = 0.0
    for name, (seed, r, pattern) in jobs.items():
        record = t.pinned(folder / name, source["files"][name])
        labels = t.pinned(teacher / name, side["files"][name])
        if labels["input"] != source["files"][name] or (labels["seed"], labels["rotation"]) != (seed, r):
            raise ValueError("wrong label input")
        aligned(record, labels["rows"], r, pattern)
        rows, drift = score(bot, t.command(record, seed, r, pattern)["ends"])
        for row, label in zip(rows, labels["rows"], strict=True):
            if row["actor"] != label["actor"]:
                raise ValueError("seat mismatch")
            row.update(index=label["index"], observation=label["observation"])
        maximum = max(maximum, drift)
        ends += len(rows)
        t.write(out / name, dict(input=source["files"][name], teacher=side["files"][name], rows=rows))
        files[name] = t.sha256(out / name)
        if len(files) % 16 == 0:
            print(len(files), ends, time.monotonic() - start, flush=True)
    if (
        ends != source["ends"]
        or ends != 16546
        or t.source_revision() != rev
        or float32_identity(bot) != t.PRECISION
        or any(
            t.sha256(path / k) != receipt["files"][k]
            for path, receipt in ((folder, source), (teacher, side), (out, dict(files=files)))
            for k in jobs
        )
        or t.sha256(folder / "DONE.json") != pilot.QUAL
        or t.sha256(teacher / "DONE.json") != pilot.SIDE
    ):
        raise ValueError("qualification changed")
    t.write(
        out / "DONE.json",
        dict(
            source=rev,
            input=pilot.QUAL,
            teacher=pilot.SIDE,
            files=files,
            ends=ends,
            max_probability_error=maximum,
            tolerance=TOL,
            precision=t.PRECISION,
            identity=bot.admission_identity(),
            threads={k: os.getenv(k) for k in t.THREADS},
            backend=t.BACKEND,
            workers=1,
            seconds=time.monotonic() - start,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
