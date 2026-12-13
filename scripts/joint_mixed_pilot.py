"""Offline mixed pilot. One pool, sealed shards. Declaration in #172 comment 7670691478."""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
from pathlib import Path
import sys
import time

from scripts import joint_mixed_control as control
from scripts.joint_mixed_capture import PLAN as QUALIFICATION, capture, schedule, sha256, write

SPEC = Path(__file__).resolve().parents[1] / "experiments/joint-172-mixed-pilot.json"
PIN = "0b4d31e15e04be0f16579168032e394fb490f546e8a92cc3e42ecf871f455478"
FULL = "d94855695609aa21ded98fdc230decb9a3f8cacf25b6d81029b50505eb9ef4e8"
TEACHER = "624bcbfaf86b5ac38011080563857f29ce7867995eba09f018a6494b19261650"
CONTROL_HEAD = "d199b29e1425867287c5562f8a93b58a639531df"


def plan():
    cfg = control.pinned(SPEC, PIN)
    if cfg["boards_per_shard"] != QUALIFICATION["blocks"] or any(
        cfg[k] != QUALIFICATION[k] for k in ("rotations", "max_actions", "greedy", "hybrid")
    ):
        raise ValueError("qualification changed")
    return cfg


def shard(index):
    cfg = plan()
    if index not in range(cfg["shards"]):
        raise ValueError("invalid shard")
    first = cfg["seeds"][0] + 64 * index
    boards = sorted(range(first, first + 64), key=lambda s: hashlib.sha256(f"mixed-172-v1:{s}".encode()).digest())
    assignments = [
        (pattern, "dev" if (i + 1) % cfg["dev_every"] == 0 else "train")
        for pattern, n in cfg["boards_per_shard"]
        for i in range(n)
    ]
    return [(seed, r, p, k) for seed, (p, k) in zip(boards, assignments, strict=True) for r in range(4)]


def isolated(roles):
    first, count = plan()["seeds"]
    for rows in roles.values():
        for _, seed in rows:
            if first <= seed < first + count:
                raise ValueError("Full500 overlap")


def qualify(folder, teacher, stock, digest):
    done, runtime = control.check(folder)
    baseline = control.pinned(stock / "DONE.json", digest)
    prev = control.pinned(stock / "start.json", baseline["start"])["runtime"]
    labels = control.pinned(teacher / "DONE.json", TEACHER)
    if (
        prev["source"] != dict(head=CONTROL_HEAD, dirty=False)
        or baseline["truncated"]
        or any(
            prev[k] != runtime[k] for k in ("capture", "flags", "backend", "precision", "greedy", "release", "openhex")
        )
        or labels["capture"] != control.CAPTURE
        or set(labels["files"]) != set(done["files"])
    ):
        raise ValueError("incompatible qualification")
    ends = 0
    for (seed, r, p), row in zip(schedule(), baseline["rows"], strict=True):
        name = f"{seed}-{r}.json"
        ref = control.pinned(folder / name, done["files"][name])
        control.compare(ref["game"], row)
        side = control.pinned(teacher / name, labels["files"][name])
        if (
            side["input"] != done["files"][name]
            or side["seed"] != seed
            or side["rotation"] != r
            or [[x["index"], x["actor"]] for x in side["rows"]] != ref["ends"]
            or any(x["policy"] != p[(x["actor"] - r) % 4] for x in side["rows"])
        ):
            raise ValueError("teacher alignment")
        ends += len(side["rows"])
    if ends != done["ends"]:
        raise ValueError("missing labels")
    return runtime


def collect(pool, folder, index, identity):
    start = time.monotonic()
    folder.mkdir(mode=0o700)
    entries = shard(index)
    jobs = [(folder, s, r, p, identity) for s, r, p, _ in entries]
    files = {}
    for (s, r, p, role), (name, pin, n, size) in zip(entries, pool.map(capture, jobs), strict=True):
        if name != f"{s}-{r}.json" or name in files or n < 1 or size != (folder / name).stat().st_size:
            raise ValueError("bad game")
        files[name] = dict(seed=s, rotation=r, pattern=p, role=role, ends=n, bytes=size, sha256=pin)
    if len(files) != 256 or any(sha256(folder / k) != v["sha256"] for k, v in files.items()):
        raise ValueError("changed shard")
    return write(folder / "shard.json", dict(index=index, files=files, seconds=time.monotonic() - start))


def run(folder, teacher, stock, digest, full, out, workers):
    start = time.monotonic()
    cfg = plan()
    if not 1 <= workers <= 6:
        raise ValueError("worker budget")
    isolated(control.pinned(full, FULL)["roles"])
    runtime = qualify(folder, teacher, stock, digest)
    out.mkdir(mode=0o700)
    pin = write(
        out / "start.json",
        dict(runtime=runtime, control=digest, teacher=TEACHER, full=FULL, declaration=PIN, plan=cfg, workers=workers),
    )
    shards = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i in range(cfg["shards"]):
            key = f"shard-{i:02d}"
            shards[key] = collect(pool, out / key, i, runtime["greedy"])
            print("games", 256 * len(shards), time.monotonic() - start, flush=True)
    if (
        sha256(out / "start.json") != pin
        or sha256(full) != FULL
        or plan() != cfg
        or qualify(folder, teacher, stock, digest) != runtime
    ):
        raise ValueError("changed inputs")
    for key, receipt in shards.items():
        files = control.pinned(out / key / "shard.json", receipt)["files"]
        if any(sha256(out / key / name) != v["sha256"] for name, v in files.items()):
            raise ValueError("trajectory changed")
    print(write(out / "DONE.json", dict(start=pin, shards=shards, truncated=0, seconds=time.monotonic() - start)))


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        sys.argv[4],
        Path(sys.argv[5]),
        Path(sys.argv[6]),
        int(sys.argv[7]),
    )
