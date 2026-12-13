"""Offline teacher targets for #172 mixed pilot. Preserve separate role and driver metrics."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys
import time

from scripts import joint_mixed_teacher as t

PILOT = "9aa6641e3bb80b34a62735cdf16912ec7ce14990"
DECL = "0b4d31e15e04be0f16579168032e394fb490f546e8a92cc3e42ecf871f455478"
QUAL = "ee5f3b77b7268e551a532ee93df8d19f02f921e16935f52805138c795f69ceb9"
SIDE = "624bcbfaf86b5ac38011080563857f29ce7867995eba09f018a6494b19261650"
FULL = "d94855695609aa21ded98fdc230decb9a3f8cacf25b6d81029b50505eb9ef4e8"


def expected(i):
    if i not in range(32):
        raise ValueError("shard")
    first = 15920000 + 64 * i
    seeds = sorted(range(first, first + 64), key=lambda s: hashlib.sha256(f"mixed-172-v1:{s}".encode()).digest())
    patterns = [p for p, n in t.PLAN["blocks"] for _ in range(n)]
    return {
        f"{s}-{r}.json": dict(seed=s, rotation=r, pattern=patterns[j], role="dev" if j % 4 == 3 else "train")
        for j, s in enumerate(seeds)
        for r in range(4)
    }


def archive(folder, digest, control, receipt):
    done = t.pinned(folder / "DONE.json", digest)
    start = t.pinned(folder / "start.json", done["start"])
    rt = start["runtime"]
    teacher = t.pinned(receipt, t.REPLAY)["teacher"]
    if (
        done["truncated"] != 0
        or set(done["shards"]) != {f"shard-{i:02d}" for i in range(32)}
        or start["declaration"] != DECL
        or start["control"] != control
        or start["teacher"] != SIDE
        or start["full"] != FULL
        or start["workers"] != 6
        or rt["source"] != dict(head=PILOT, dirty=False)
        or rt["capture"] != QUAL
        or rt["precision"] != t.PRECISION
        or rt["backend"] != "cython"
        or rt["flags"] != {k: "1" for k in (*t.THREADS, "CATAN_TILES_ACCEL")}
        or rt["release"] != list(t.RELEASES[t.PLAN["hybrid"]])
        or rt["openhex"] != t.verify()
        or rt["greedy"] != t.catanrl.identity(t.catanrl.ROOT / "runs/external/catanrl", t.TIGHT)
    ):
        raise ValueError("wrong capture")
    return done["shards"], teacher


def manifest(folder, i, digest):
    shard = t.pinned(folder / "shard.json", digest)
    files = shard["files"]
    jobs = expected(i)
    if shard["index"] != i or set(files) != set(jobs):
        raise ValueError("partial shard")
    for name, job in jobs.items():
        if any(files[name][k] != v for k, v in job.items()) or files[name]["ends"] < 1:
            raise ValueError("assignment")
    return files


def environment():
    if t.BACKEND != "cython" or any(os.getenv(k) != "1" for k in t.THREADS):
        raise ValueError("worker environment")


def process(job):
    folder, out, i, digest, teacher = job
    environment()
    files = manifest(folder, i, digest)
    out.mkdir(mode=0o700)
    groups = defaultdict(list)
    pins = {}
    worker = t.runtime()
    try:
        if worker.identity != teacher:
            raise ValueError("teacher identity")
        for name, m in files.items():
            record = t.pinned(folder / name, m["sha256"])
            rows = t.labels(worker, record, m["seed"], m["rotation"], m["pattern"])
            if len(rows) != m["ends"] or (folder / name).stat().st_size != m["bytes"]:
                raise ValueError("trajectory size")
            for row in rows:
                groups[(m["role"], m["pattern"], row["policy"])].append(row)
            t.write(out / name, dict(input=m, rows=rows))
            pins[name] = t.sha256(out / name)
    finally:
        worker.close()
    metrics = [dict(role=r, pattern=p, policy=k, **t.describe(rows)) for (r, p, k), rows in sorted(groups.items())]
    t.write(out / "shard.json", dict(index=i, input=digest, files=pins, metrics=metrics))
    return t.sha256(out / "shard.json")


def check(job, pin):
    folder, out, i, digest, _ = job
    files = manifest(folder, i, digest)
    saved = t.pinned(out / "shard.json", pin)
    if saved["index"] != i or saved["input"] != digest or set(saved["files"]) != set(files):
        raise ValueError("partial output")
    for name, m in files.items():
        if t.sha256(folder / name) != m["sha256"] or t.sha256(out / name) != saved["files"][name]:
            raise ValueError("changed file")
    if sum(x["ends"] for x in saved["metrics"]) != sum(m["ends"] for m in files.values()):
        raise ValueError("handoff count")
    return sum(m["ends"] for m in files.values())


def run(folder, digest, control, receipt, out, workers):
    start = time.monotonic()
    rev = t.source_revision()
    environment()
    if rev["dirty"] or not rev["head"] or not 1 <= workers <= 6:
        raise ValueError("source or budget")
    shards, teacher = archive(folder, digest, control, receipt)
    out.mkdir(mode=0o700)
    jobs = [(folder / k, out / k, i, shards[k], teacher) for i, k in enumerate(sorted(shards))]
    pins = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for job, pin in zip(jobs, pool.map(process, jobs), strict=True):
            pins[job[0].name] = pin
            print("games", 256 * len(pins), time.monotonic() - start, flush=True)
    ends = sum(check(job, pins[job[0].name]) for job in jobs)
    if archive(folder, digest, control, receipt) != (shards, teacher) or rev != t.source_revision():
        raise ValueError("inputs changed")
    t.write(
        out / "DONE.json",
        dict(
            source=rev,
            capture=digest,
            control=control,
            replay=t.REPLAY,
            teacher=teacher,
            workers=workers,
            threads={k: os.getenv(k) for k in t.THREADS},
            backend=t.BACKEND,
            shards=pins,
            ends=ends,
            seconds=time.monotonic() - start,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]), int(sys.argv[6]))
