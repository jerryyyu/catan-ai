"""Paired TRAIN diagnostics. Scores before endTurn are teacher predictions, not rollout outcomes."""

from collections import Counter
import math
import os
from pathlib import Path
import sys
import time

from scripts import joint_handoff_policy as h
from tools.openhex.client import LocalTable
from tools.openhex.fast_state_copy import fast_engine_type

t = h.t
PIN = "d39b49eabbe2ced9aaf2970bf65e040dbace6d191fd14774980e92c2d8dbd181"
KINDS = {"BUILD_ROAD": "buildRoad", "MARITIME_TRADE": "tradeWithBank"}


def branch(worker, seed, log, index, ends, wire, root):
    step = ends[-1]
    color = step["color"]
    if log[index] != [color, {"type": "endTurn"}]:
        raise ValueError("wrong branch point")
    table = LocalTable(seed)
    table.engine = fast_engine_type()(rng=table.engine.rng)
    client = table.client(color)
    client.enable_events()
    for c, a in log[:index]:
        if not table.submit(c, a)["success"]:
            raise ValueError("prefix rejected")
    cursor = client.event_cursor()
    if not table.submit(color, wire)["success"]:
        raise ValueError("branch rejected")
    if table.state.winner:
        if table.state.winner.value != color:
            raise ValueError("wrong winner")
        return dict(terminal=True)
    child = dict(step, state=client.get_state(step["id"])["state"], events=client.get_events(cursor))
    if not table.submit(color, {"type": "endTurn"})["success"]:
        raise ValueError("cannot hand off")
    # No subsequent events from the recorded trajectory may enter the branch.
    prefix = [x for x in ends if x["color"] == color]
    reply = worker.call(dict(op="handoff_policy", ends=prefix + [child]))
    before, after = reply[-2:]
    if (
        len(reply) != len(prefix) + 1
        or before["digest"] != root["digest"]
        or before["menu"] != root["menu"]
        or before["values"] != root["values"]
        or after["digest"] == before["digest"]
    ):
        raise ValueError("changed root or unchanged child")
    v = after["values"]
    if len(v) != 4 or not all(0 <= x <= 1 for x in v) or sum(v) <= 0:
        raise ValueError("invalid child")
    pref = h.preference(after["menu"])
    return dict(terminal=False, child=after["digest"], values=v, next_top=pref["top"], forced=pref["forced"])


def paired(worker, record, job, prior, stop):
    cmd = t.command(record, *job)
    cmd["op"] = "branches"
    reply = worker.call(cmd)
    rows = []
    for pos, ((index, actor), ref, base, response) in enumerate(
        zip(record["ends"], prior["rows"], stop["rows"], reply, strict=True)
    ):
        policy = job[2][(actor - job[1]) % 4]
        expected = dict(index=index, actor=actor, policy=policy, observation=response["digest"])
        if (
            any(ref[k] != v for k, v in expected.items())
            or ref["values"] != response["values"]
            or base != dict(**expected, **h.preference(response["menu"]))
        ):
            raise ValueError("failed root replay")
        kind = base["top"]
        if policy != "H" or kind not in KINDS:
            continue
        wire = response["wire"]
        if not wire or wire["type"] != KINDS[kind]:
            raise ValueError("wrong action")
        child = branch(worker, job[0], record["log"], index, cmd["ends"][: pos + 1], wire, response)
        rows.append(dict(**expected, kind=kind, wire=wire, root=ref["values"], **child))
    return rows


def summarize(rows):
    result = {}
    for kind in KINDS:
        subset = [r for r in rows if r["kind"] == kind]
        live = [r for r in subset if not r["terminal"]]
        delta = [r["values"][0] - r["root"][0] for r in live]
        result[kind] = dict(
            total=len(subset),
            terminal=len(subset) - len(live),
            mean_actor_delta=math.fsum(delta) / len(delta) if delta else None,
            positive=sum(x > 0 for x in delta),
            next_top=dict(Counter(r["next_top"] for r in live)),
        )
    return result


def run(folder, prior, stop, out):
    start = time.monotonic()
    rev = t.source_revision()
    flags = {k: os.getenv(k) for k in t.THREADS}
    end = t.pinned(stop / "DONE.json", PIN)
    base = t.pinned(prior / "DONE.json", end["prior"])
    done = t.pinned(folder / "DONE.json", base["capture"])
    meta = t.pinned(folder / "start.json", done["start"])
    jobs = t.schedule()
    if (
        rev["dirty"]
        or t.BACKEND != "cython"
        or set(flags.values()) != {"1"}
        or not end["summary"]["qualified"]
        or meta["openhex"] != t.verify()
        or any(set(stage["files"]) != set(jobs) for stage in (end, base, done))
    ):
        raise ValueError("unqualified input or runtime")
    worker = t.runtime()
    files = {}
    all_rows = []
    try:
        if worker.identity != base["teacher"] or worker.identity != end["teacher"]:
            raise ValueError("changed teacher")
        out.mkdir(mode=0o700)
        for name, job in jobs.items():
            record = t.pinned(folder / name, done["files"][name])
            ref = t.pinned(prior / name, base["files"][name])
            check = t.pinned(stop / name, end["files"][name])
            if ref["input"] != done["files"][name] or any((s["seed"], s["rotation"]) != job[:2] for s in (ref, check)):
                raise ValueError("different game")
            rows = paired(worker, record, job, ref, check)
            all_rows.extend(rows)
            t.write(out / name, dict(seed=job[0], rotation=job[1], rows=rows))
            files[name] = t.sha256(out / name)
            if len(files) % 16 == 0:
                print(len(files), len(all_rows), time.monotonic() - start, flush=True)
    finally:
        worker.close()
    summary = summarize(all_rows)
    if (
        any(summary[k]["total"] != end["summary"]["hybrid"]["alternatives"][k] for k in KINDS)
        or rev != t.source_revision()
        or meta["openhex"] != t.verify()
        or any(
            t.sha256(root / n) != digest
            for root, pins in [(folder, done["files"]), (prior, base["files"]), (stop, end["files"]), (out, files)]
            for n, digest in pins.items()
        )
        or any(
            t.sha256(root / "DONE.json") != pin
            for root, pin in [(folder, base["capture"]), (prior, end["prior"]), (stop, PIN)]
        )
    ):
        raise ValueError("coverage or provenance drift")
    t.write(
        out / "DONE.json",
        dict(
            source=rev,
            prior=PIN,
            files=files,
            threads=flags,
            workers=1,
            backend=t.BACKEND,
            teacher=worker.identity,
            elapsed=time.monotonic() - start,
            use="TRAIN diagnostic only",
            summary=summary,
        ),
    )
    print(t.sha256(out / "DONE.json"), summary)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
