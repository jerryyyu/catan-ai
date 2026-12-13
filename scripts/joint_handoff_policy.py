"""TRAIN diagnostic for stopping decisions. The external trade judge is outside this policy menu."""

from collections import Counter
import math
import os
from pathlib import Path
import sys
import time

from scripts import joint_mixed_teacher as t

BASE = "9ade1e2578fd3ecb23936d7e3f2a2400c1328e05"


def preference(menu):
    ids = [i for i, _, _ in menu]
    if (
        ids != sorted(set(ids))
        or any(type(i) is not int or i < 0 or not isinstance(k, str) or not k or not math.isfinite(s) for i, k, s in menu)
        or sum(k == "END_TURN" for _, k, _ in menu) != 1
    ):
        raise ValueError("invalid policy menu")
    ranked = sorted(menu, key=lambda x: -x[2])
    rank = next(i for i, (_, k, _) in enumerate(ranked) if k == "END_TURN")
    gap = ranked[0][2] - ranked[rank][2]
    return dict(
        menu=menu,
        forced=len(menu) == 1,
        top=ranked[0][1],
        end_rank=rank + 1,
        gap=gap,
        end_probability=math.exp(-gap) / sum(math.exp(s - ranked[0][2]) for _, _, s in menu),
    )


def replay(worker, record, job, prior):
    seed, r, pattern = job
    if (prior["seed"], prior["rotation"]) != (seed, r):
        raise ValueError("wrong game")
    cmd = t.command(record, *job)
    cmd["op"] = "handoff_policy"
    reply = worker.call(cmd)
    rows = []
    for (index, actor), row, response in zip(record["ends"], prior["rows"], reply, strict=True):
        policy = pattern[(actor - r) % 4]
        if (
            row["index"] != index
            or row["actor"] != actor
            or row["policy"] != policy
            or row["observation"] != response["digest"]
            or row["values"] != response["values"]
        ):
            raise ValueError("teacher mismatch")
        rows.append(
            dict(
                index=index, actor=actor, policy=policy, observation=row["observation"], **preference(response["menu"])
            )
        )
    return rows


def stats(rows):
    choices = [x for x in rows if not x["forced"]]
    other = [x for x in choices if x["end_rank"] > 1]
    return dict(
        total=len(rows),
        choices=len(choices),
        forced=len(rows) - len(choices),
        continue_count=len(other),
        strong=sum(x["gap"] >= 1 for x in other),
        alternatives=dict(Counter(x["top"] for x in other)),
    )


def summarize(groups):
    control = stats(groups["G"])
    if not control["choices"] or control["continue_count"]:
        return dict(qualified=False, greedy=control)
    return dict(qualified=True, greedy=control, hybrid=stats(groups["H"]))


def run(folder, prior, pin, out):
    start = time.monotonic()
    rev = t.source_revision()
    jobs = t.schedule()
    flags = {k: os.getenv(k) for k in t.THREADS}
    base = t.pinned(prior / "DONE.json", pin)
    done = t.pinned(folder / "DONE.json", base["capture"])
    meta = t.pinned(folder / "start.json", done["start"])
    if (
        rev["dirty"]
        or t.BACKEND != "cython"
        or set(flags.values()) != {"1"}
        or base["source"] != dict(head=BASE, dirty=False)
        or base["replay"] != t.REPLAY
        or base["backend"] != "cython"
        or set(base["files"]) != set(jobs)
        or set(done["files"]) != set(jobs)
        or meta["source"] != dict(head=t.CAPTURE, dirty=False)
        or meta["declaration"] != t.DECLARATION
        or meta["openhex"] != t.verify()
        or done["truncated"] != 0
    ):
        raise ValueError("wrong inputs or runtime")
    worker = t.runtime()
    groups = {"H": [], "G": []}
    files = {}
    try:
        if worker.identity != base["teacher"]:
            raise ValueError("changed teacher")
        out.mkdir(mode=0o700)
        for name, job in jobs.items():
            ref = t.pinned(prior / name, base["files"][name])
            if ref["input"] != done["files"][name]:
                raise ValueError("wrong input")
            record = t.pinned(folder / name, ref["input"])
            rows = replay(worker, record, job, ref)
            for x in rows:
                groups[x["policy"]].append(x)
            t.write(out / name, dict(seed=job[0], rotation=job[1], rows=rows))
            files[name] = t.sha256(out / name)
            if len(files) % 16 == 0:
                print(len(files), time.monotonic() - start, flush=True)
    finally:
        worker.close()
    if (
        sum(map(len, groups.values())) != done["ends"]
        or t.source_revision() != rev
        or t.sha256(prior / "DONE.json") != pin
        or t.sha256(folder / "DONE.json") != base["capture"]
        or t.sha256(folder / "start.json") != done["start"]
        or any(
            t.sha256(root / n) != h
            for root, pins in [(folder, done["files"]), (prior, base["files"]), (out, files)]
            for n, h in pins.items()
        )
    ):
        raise ValueError("changed artifacts")
    result = summarize(groups)
    t.write(
        out / "DONE.json",
        dict(
            source=rev,
            prior=pin,
            files=files,
            threads=flags,
            workers=1,
            backend=t.BACKEND,
            teacher=worker.identity,
            elapsed=time.monotonic() - start,
            summary=result,
        ),
    )
    print(t.sha256(out / "DONE.json"), result["qualified"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
