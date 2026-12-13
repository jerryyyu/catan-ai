"""Offline TRAIN qualification only. Never send labels or unfiltered logs to the teacher."""

import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from catan_ai.hybrid_serving import PRIMARY, RELEASES
from scripts.joint_teacher_pilot import BACKEND, pinned, sha256, source_revision, verify, write
from scripts.joint_teacher_replay import events, runtime
from tools.openhex import catanrl
from tools.openhex.arena import row_healthy

CAPTURE = "5669b5a962a644953f235e30f00d04c3ea65c2c8"
DECLARATION = "8b588ed6edd904b4ae0b54c99909d13562366e593b8de079e603da5fdc86aa28"
REPLAY = "a00ca10213fb8a833822a5b8c214704c22d9f8b614be1558f70ee8c32b4ae29b"
TIGHT = "openhex-v2-tight-batch"
SPEC = {"H": "plugin:scripts.joint_mixed_capture:driver", "G": "plugin:tools.openhex.catanrl:make:" + TIGHT}
PRECISION = dict(tiles_dtype="float32", setup_dtype="float32", tiles_kernel="accelerate", setup_kernel="accelerate")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")


PLAN = dict(
    role="train-qualification-only",
    seeds=[15840000, 64],
    rotations=4,
    blocks=[["HGGG", 32], ["HHGG", 8], ["HGHG", 8], ["HHHG", 8], ["GGGG", 8]],
    hybrid="planner_hybrid_158k",
    greedy=TIGHT,
    max_actions=5000,
)


def schedule():
    blocks = [p for p, n in PLAN["blocks"] for _ in range(n)]
    return {f"{s}-{r}.json": (s, r, pattern) for s, pattern in enumerate(blocks, 15840000) for r in range(4)}


def command(record, seed, r, pattern):
    game, log = record["game"], record["log"]
    seats = [SPEC[pattern[(i - r) % 4]] for i in range(4)]
    winner = game["winner_position"]
    plugins = game["plugin_diagnostics"]
    if (
        record["pattern"] != pattern
        or game["seed"] != seed
        or game["rotation"] != r
        or game["seats"] != seats
        or not row_healthy(game)
        or game["truncated"]
        or winner not in range(4)
        or game["winner_spec"] != seats[winner]
        or len(log) != game["actions"]
        or len(log) > 5000
        or any(game[k] != [0] * 4 for k in ("defaults", "fallbacks", "reply_fallbacks", "bridge_errors", "rejected"))
        or set(plugins) != {str(i) for i, k in enumerate(seats) if k == SPEC["G"]}
        or any(
            x["actions"] < 1 or x["errors"] or x["native_fallbacks"] or x["replay_mismatches"] for x in plugins.values()
        )
        or record["precision"] != (PRECISION if "H" in pattern else None)
    ):
        raise ValueError("invalid trajectory")
    colors = game["turn_order"]
    ends = [[i, colors.index(c)] for i, (c, a) in enumerate(log) if a["type"] == "endTurn"]
    if not ends or ends != record["ends"]:
        raise ValueError("invalid handoffs")
    cmd = events(
        seed, 16 * seed + 4 * r, log, game["action_trace_sha256"], expected=(colors, colors[winner], game["turns"])
    )
    if [e["actor"] for e in cmd["ends"]] != [a for _, a in ends]:
        raise ValueError("actor mismatch")
    return cmd


def labels(worker, record, seed, r, pattern):
    cmd = command(record, seed, r, pattern)
    reply = worker.call(cmd)
    if reply != worker.call(cmd):
        raise ValueError("teacher drift")
    rows = []
    for (index, actor), pred in zip(record["ends"], reply, strict=True):
        v = np.asarray(pred["values"], dtype=float)
        if (
            v.shape != (4,)
            or not np.isfinite(v).all()
            or v.min() < 0
            or v.max() > 1
            or v.sum() == 0
            or not re.fullmatch("[0-9a-f]{64}", pred["digest"])
        ):
            raise ValueError("bad teacher output")
        rows.append(
            dict(
                index=index,
                actor=actor,
                policy=pattern[(actor - r) % 4],
                winner_relative=(record["game"]["winner_position"] - actor) % 4,
                observation=pred["digest"],
                values=v.tolist(),
            )
        )
    return rows


def describe(rows):
    if not rows:
        raise ValueError("missing policy")
    v = np.array([row["values"] for row in rows])
    w = np.array([row["winner_relative"] for row in rows])
    total = v.sum(axis=1)
    norm = v / total[:, None]
    return dict(
        ends=len(rows),
        mean_sum=total.mean(),
        actor_brier=np.mean((v[:, 0] - (w == 0)) ** 2),
        normalized_actor_brier=np.mean((norm[:, 0] - (w == 0)) ** 2),
        normalized_nll=-np.log(norm[np.arange(len(w)), w].clip(1e-12, 1)).mean(),
    )


def run(folder, digest, receipt, out):
    start = time.monotonic()
    rev = source_revision()
    done = pinned(folder / "DONE.json", digest)
    meta = pinned(folder / "start.json", done["start"])
    teacher = pinned(receipt, REPLAY)["teacher"]
    jobs = schedule()
    flags = {k: os.getenv(k) for k in THREADS}
    if (
        rev["dirty"]
        or BACKEND != "cython"
        or set(flags.values()) != {"1"}
        or done["truncated"] != 0
        or set(done["files"]) != set(jobs)
        or meta["backend"] != "cython"
        or meta["source"] != dict(head=CAPTURE, dirty=False)
        or meta["declaration"] != DECLARATION
        or meta["plan"] != PLAN
        or PRIMARY != PLAN["hybrid"]
        or meta["precision"] != PRECISION
        or meta["release"] != list(RELEASES[PRIMARY])
        or meta["flags"] != {**flags, "CATAN_TILES_ACCEL": "1"}
        or meta["workers"] < 1
        or meta["openhex"] != verify()
        or meta["greedy"] != catanrl.identity(catanrl.ROOT / "runs/external/catanrl", TIGHT)
    ):
        raise ValueError("invalid capture or runtime")
    out.mkdir(mode=0o700)
    worker = runtime()
    groups = {"G": [], "H": []}
    files = {}
    try:
        if worker.identity != teacher:
            raise ValueError("changed teacher")
        for name, job in jobs.items():
            record = pinned(folder / name, done["files"][name])
            rows = labels(worker, record, *job)
            for row in rows:
                groups[row["policy"]].append(row)
            write(out / name, dict(seed=job[0], rotation=job[1], input=done["files"][name], rows=rows))
            files[name] = sha256(out / name)
            if len(files) % 16 == 0:
                print(len(files), time.monotonic() - start, flush=True)
    finally:
        worker.close()
    if (
        source_revision() != rev
        or sha256(receipt) != REPLAY
        or sha256(folder / "DONE.json") != digest
        or sha256(folder / "start.json") != done["start"]
        or sum(map(len, groups.values())) != done["ends"]
        or sum((folder / k).stat().st_size for k in jobs) != done["bytes"]
        or any(sha256(folder / k) != done["files"][k] or sha256(out / k) != files[k] for k in jobs)
    ):
        raise ValueError("changed inputs or partial replay")
    write(
        out / "DONE.json",
        dict(
            source=rev,
            capture=digest,
            replay=REPLAY,
            teacher=teacher,
            files=files,
            summaries={k: describe(v) for k, v in groups.items()},
            elapsed=time.monotonic() - start,
            threads=flags,
            backend=BACKEND,
            workers=1,
        ),
    )
    print(sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]))
