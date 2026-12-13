"""Offline #172 teacher values on pinned, preselected Greedy TRAIN games."""

from concurrent.futures import ProcessPoolExecutor
from collections import deque
from itertools import islice
from functools import cache
from pathlib import Path
from zipfile import ZipFile
import gzip
import hashlib
import json
import os
import sys
import time

import numpy as np

from catan_ai.unified_graph_features import GLOBAL, PHASES
from catan_ai.unified_history import history_ids
from scripts.joint_cache import unpack
from scripts.joint_events import PublicHistory
from scripts.joint_inputs import BoardEncoder, KINDS
from scripts.joint_openhex import prepared_reconstruction
from scripts.joint_teacher_pilot import (
    BACKEND,
    FIT,
    participant_seed,
    pinned,
    sha256,
    source_revision,
    verify,
    write,
)
from scripts.joint_teacher_replay import events, runtime, PILOT

BASE = "30343c0aac6044d35ac18f60b4a133763a014d5a"
TRAIN = "2ce33114bccb1c62f55de94819f971d7fdb3ddb52d9848c821da813c8515839d"
SIZE = 10000


def entries(meta):
    rows = [
        (f"greedy-{i}", seed)
        for i in range(31, 37)
        for name, seed in meta["roles"]["train"]
        if name == f"greedy-{i}"
    ]
    seeds = [s for _, s in rows]
    if (
        len(set(seeds)) != 11504
        or hashlib.sha256(json.dumps(seeds).encode()).hexdigest() != TRAIN
        or set(seeds).intersection(s for _, s in meta["roles"]["dev"])
    ):
        raise ValueError("unexpected split")
    return rows[:SIZE]


def handoffs(data, winner, cmd):
    # Find action-to-roll transitions, including forced and policy-masked turns.
    phase = data["graph"][:, GLOBAL, : len(PHASES)].argmax(1)
    indices = list(
        np.flatnonzero((phase[:-1] == PHASES.index("actions")) & (phase[1:] == PHASES.index("roll")))
    )
    if len(indices) + 1 == len(cmd["ends"]) and phase[-1] == PHASES.index("actions"):
        indices.append(len(phase) - 1)
    if not indices or len(indices) != len(cmd["ends"]):
        raise ValueError("wrong end count")
    histories = {}
    encoder = BoardEncoder()
    board = cmd["ends"][0]["state"]["board"]
    reconstruct = prepared_reconstruction(board)
    for i, step in zip(indices, cmd["ends"], strict=True):
        actor = step["actor"]
        state = step["state"]
        if actor not in histories:
            histories[actor] = PublicHistory(state["turnOrder"], board)
        history = histories[actor].update(step["events"])
        _, obs, _ = reconstruct(state, step["color"], board, decision="actions")
        pick, target, _ = data["labels"][i]
        if (
            obs.seat != actor
            or target != (winner - actor) % 4
            or not np.array_equal(history_ids(history, actor), data["history"][i])
            or not np.array_equal(encoder.graph(obs), data["graph"][i])
        ):
            raise ValueError("student input or outcome mismatch")
        lo, hi = data["offsets"][i : i + 2]
        kinds = data["actions"][lo:hi, 1]
        if np.sum(kinds == KINDS.index("end_turn")) != 1 or (
            pick >= 0 and kinds[pick] != KINDS.index("end_turn")
        ):
            raise ValueError("not an end turn")
    return [int(i) for i in indices]


@cache
def archive(path):
    return ZipFile(path)


@cache
def teacher():
    return runtime()


def score(job):
    path, seed, digest, winner, log, identity = job
    data = unpack(archive(path).read(str(seed)))
    cmd = events(seed, participant_seed(seed, 0, 0), [(a["color"], a["action"]) for a in log], digest)
    indices = handoffs(data, winner, cmd)
    worker = teacher()
    if worker.identity != identity:
        raise ValueError("teacher changed")
    results = worker.call(cmd)
    values = np.asarray([r["values"] for r in results])
    if (
        values.shape != (len(indices), 4)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values > 1).any()
        or (values.sum(1) <= 0).any()
    ):
        raise ValueError("invalid teacher output")
    return seed, dict(
        indices=indices, trace=digest, values=values.tolist(), observations=[r["digest"] for r in results]
    )


def jobs(root, raw, meta, selection, identity, pins):
    for i in range(31, 37):
        name = f"greedy-{i}"
        folder = root / "input" / name
        cache_meta = pinned(folder / "DONE.json", meta["inputs"][name])
        source = meta["config"]["source_sha256"][name]
        shard = pinned(raw / f"shard-{i:05}.receipt.json", source)
        if (
            cache_meta["input_sha256"] != source
            or shard["openhex"] != verify()
            or shard["comparator"]["checkpoint_sha256"] != identity["checkpoint_sha256"]
        ):
            raise ValueError("wrong archive")
        games = {g["seed"]: g for g in shard["games"]}
        path = folder / "games.zip"
        log = raw / f"shard-{i:05}.jsonl.gz"
        for file, pin in [(path, cache_meta["archive_sha256"]), (log, shard["data_sha256"])]:
            if sha256(file) != pin:
                raise ValueError("changed input")
            pins[file] = pin
        wanted = {s for k, s in selection if k == name}
        with gzip.open(log) as stream:
            for line in stream:
                game = json.loads(line)
                s = game["seed"]
                if s not in wanted:
                    continue
                wanted.remove(s)
                info = games[s]
                if (
                    not info["exported"]
                    or not info["healthy"]
                    or info["truncated"]
                    or info["native_fallbacks"]
                    or game["winnerBotId"] != f"greedy-seat-{info['winner_position']}"
                ):
                    raise ValueError("invalid training game")
                yield (
                    path,
                    s,
                    info["action_trace_sha256"],
                    info["winner_position"],
                    game["actionLog"],
                    identity,
                )
        if wanted:
            raise ValueError("missing TRAIN game")


def bounded(pool, stream, limit):
    pending = deque(pool.submit(score, job) for job in islice(stream, limit))
    while pending:
        yield pending.popleft().result()
        for job in islice(stream, 1):
            pending.append(pool.submit(score, job))


def run(root, raw, pilot, qualification, pin, out, workers):
    started = time.monotonic()
    rev = source_revision()
    check = pinned(qualification, pin)
    saved = pinned(pilot, PILOT)
    flags = {
        k: os.environ.get(k)
        for k in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")
    }
    if (
        BACKEND != "cython"
        or rev["dirty"]
        or not 1 <= workers <= 16
        or set(flags.values()) != {"1"}
        or check["source"] != dict(head=BASE, dirty=False)
        or check["teacher"] != saved["teacher"]
        or check["openhex"] != verify()
        or check["pilot"] != PILOT
        or list(map(int, check["games"])) != saved["matching_traces"]
        or sum(n for n, _ in check["games"].values()) != 16199
        or not all(0 <= error <= 1e-6 for _, error in check["games"].values())
    ):
        raise ValueError("unverified parity or producer")
    meta = pinned(root / "fit/DONE.json", FIT)
    selection = entries(meta)
    pins = {}
    out.mkdir()
    files = {}
    total = 0
    with ProcessPoolExecutor(workers) as pool:
        stream = jobs(root, raw, meta, selection, saved["teacher"], pins)
        for seed, game in bounded(pool, stream, workers * 3):
            if selection[len(files)][1] != seed:
                raise ValueError("out of order")
            target = out / f"{seed}.json"
            write(target, game)
            files[seed] = sha256(target)
            total += len(game["indices"])
            if len(files) % 250 == 0:
                print(len(files), total, time.monotonic() - started, flush=True)
    if (
        len(files) != SIZE
        or source_revision() != rev
        or any(sha256(k) != v for k, v in pins.items())
        or any(sha256(out / f"{s}.json") != v for s, v in files.items())
    ):
        raise ValueError("changed inputs or incomplete conversion")
    write(
        out / "DONE.json",
        dict(
            source=rev,
            backend=BACKEND,
            workers=workers,
            flags=flags,
            fit=FIT,
            qualification=pin,
            teacher=saved["teacher"],
            use="training-only",
            selection=selection,
            files=files,
            rows=total,
            elapsed_s=time.monotonic() - started,
        ),
    )
    print(sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), sys.argv[5], Path(sys.argv[6]), int(sys.argv[7]))
