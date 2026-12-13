"""Stock-table negative control for the sealed mixed TRAIN qualification, #172 comment 7670621202."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

from scripts import joint_mixed_capture as c

CAPTURE = "ee5f3b77b7268e551a532ee93df8d19f02f921e16935f52805138c795f69ceb9"
HEAD = "5669b5a962a644953f235e30f00d04c3ea65c2c8"
FIELDS = (
    "seed",
    "rotation",
    "turn_order",
    "seats",
    "actions",
    "turns",
    "vp",
    "winner_position",
    "winner_spec",
    "action_trace_sha256",
)
FLAGS = ("CATAN_TILES_ACCEL", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("changed qualification file")
    return json.loads(data)


def normalized(path, digest, files):
    checkpoint = pinned(path, digest)
    for name in ("engine_binary", "scoring_binary"):
        if checkpoint["source"].pop(name) != files[name]:
            raise ValueError("checkpoint binary mismatch")
    return checkpoint


def check(folder):
    done = pinned(folder / "DONE.json", CAPTURE)
    old = pinned(folder / "start.json", done["start"])
    rev = c.arena.source_revision()
    flags = {k: os.getenv(k) for k in FLAGS}
    if (
        rev["dirty"]
        or not rev["head"]
        or c.BACKEND != "cython"
        or set(flags.values()) != {"1"}
        or os.getenv("PYTHONHASHSEED") != "0"
        or old["flags"] != flags
        or old["backend"] != c.BACKEND
        or old["source"] != dict(head=HEAD, dirty=False)
        or old["plan"] != c.PLAN
        or old["declaration"] != c.sha256(c.SPEC)
        or old["precision"] != c.PRECISION
        or old["release"] != list(c.RELEASES[c.PRIMARY])
        or done["truncated"]
        or done["ends"] != 16546
        or old["openhex"] != c.verify()
        or old["greedy"] != c.catanrl.identity(c.catanrl.ROOT / "runs/external/catanrl", c.VARIANT)
        or Path(os.environ["CATAN_PARAMETER_MODEL"]).resolve() != c.CYTHON_PARAMETER_CHECKPOINT.resolve()
    ):
        raise ValueError("invalid runtime or capture")
    c.select_parameter_checkpoint()
    files = c.source_files()
    params = c.sha256(c.CYTHON_PARAMETER_CHECKPOINT)

    def sources(items):
        return {k: v for k, v in items.items() if k not in ("engine_binary", "scoring_binary", "tiles_binary")}

    prev = folder.parent.parent / "checkpoints/planner_parameter.cython.json"
    if (
        "tiles_binary" not in files
        or sources(files) != sources(old["files"])
        or normalized(prev, old["parameters"], old["files"]) != normalized(c.CYTHON_PARAMETER_CHECKPOINT, params, files)
    ):
        raise ValueError("different engine or parameter model")
    if set(done["files"]) != {f"{s}-{r}.json" for s, r, _ in c.schedule()} or any(
        c.sha256(folder / name) != digest for name, digest in done["files"].items()
    ):
        raise ValueError("changed trajectories")
    return done, dict(
        source=rev,
        capture=CAPTURE,
        flags=flags,
        backend=c.BACKEND,
        parameters=params,
        files=files,
        precision=c.PRECISION,
        greedy=old["greedy"],
        release=old["release"],
        openhex=old["openhex"],
    )


def compare(reference, row):
    for k in FIELDS:
        if reference[k] != row[k]:
            raise ValueError(f"control mismatch at {reference['seed']} rotation {reference['rotation']}: {k}")
    return {k: row[k] for k in FIELDS}


def control(job):
    folder, seed, rotation, pattern, digest, identity = job
    saved = pinned(folder / f"{seed}-{rotation}.json", digest)
    specs = [c.HYBRID if p == "H" else c.GREEDY for p in pattern]
    if saved["pattern"] != pattern or saved["game"]["seed"] != seed:
        raise ValueError("wrong archived job")
    c.validate(saved["game"], specs, rotation)
    runtime = c.catanrl.runtime(c.VARIANT)
    if runtime.identity != identity or c.client.LocalTable is not c.TypedTable.__bases__[0]:
        raise ValueError("wrong Greedy or table")
    # Deliberately no TypedTable override and no capture_replay callback.
    row, _ = c.arena.play_game(seed, rotation, specs, c.PLAN["max_actions"])
    if c.catanrl.runtime(c.VARIANT) is not runtime:
        raise ValueError("changed worker")
    c.validate(row, specs, rotation)
    return compare(saved["game"], row)


def run(folder, out, workers):
    start = time.monotonic()
    if not 1 <= workers <= 6:
        raise ValueError("invalid worker budget")
    done, meta = check(folder)
    out.mkdir(mode=0o700)
    pin = c.write(out / "start.json", dict(runtime=meta, workers=workers))
    jobs = [(folder, s, r, k, done["files"][f"{s}-{r}.json"], meta["greedy"]) for s, r, k in c.schedule()]
    rows = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for row in pool.map(control, jobs):
            rows.append(row)
            if len(rows) % 16 == 0:
                print(len(rows), time.monotonic() - start, flush=True)
    if len(rows) != 256 or c.sha256(out / "start.json") != pin or check(folder) != (done, meta):
        raise ValueError("partial or changed control")
    print(c.write(out / "DONE.json", dict(start=pin, rows=rows, truncated=0, elapsed=time.monotonic() - start)))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
