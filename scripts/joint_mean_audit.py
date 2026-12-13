"""Read-only decomposition of #357. Buckets describe complete plans by their first action."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import NormalDist, stdev
import sys

from scripts import joint_mean_panel as panel

START = "d8aa865734960d9dae4177fd78937503db57e8121e35530b461a13e46512be2a"
HEAD = "9d4439385378b97c38ea8ddab8cdef8f7d45ab9b"


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"changed {path.name}")
    return json.loads(raw)


def validate(fork):
    g, m, n = fork["groups"], fork["moves"], fork["unique"]
    if (
        len(g) != 3
        or len(m) != 3
        or type(n) is not int
        or not 2 <= len(set(g)) <= n <= 3
        or any(type(x) is not str or not x for x in m)
    ):
        raise ValueError("invalid fork")
    outcomes = [fork["outcomes"][k] for k in panel.ARMS]
    for i, j in enumerate(g):
        if type(j) is not int or g.index(j) != j or m[j] != m[i] or (n == len(set(g)) and outcomes[i] != outcomes[j]):
            raise ValueError("invalid group")
    # Empty plans have a single possible continuation at the forced handoff.
    stops = [i for i, k in enumerate(m) if k == "end_turn"]
    if len(stops) > 1 and (n == 3 or any(g[i] != g[stops[0]] for i in stops)):
        raise ValueError("inconsistent stop")


def contrast(rows, a, b):
    i, j = panel.ARMS.index(a), panel.ARMS.index(b)
    buckets = defaultdict(Counter)
    boards = []
    for row in rows:
        net = 0
        for seat, f in enumerate(row["forks"]):
            if f is None:
                continue
            moves = f["moves"]
            same = f["groups"][i] == f["groups"][j]
            key = (moves[i], moves[j], same)
            d = int(f["outcomes"][a]["winner"] == seat) - int(f["outcomes"][b]["winner"] == seat)
            net += d
            buckets[key][d] += 1
        boards.append(net / 4)
    slots = 4 * len(rows)
    parts = []
    for (left, right, same), counts in sorted(buckets.items()):
        parts.append(
            dict(
                a=left,
                b=right,
                same_first=same,
                only_a=counts[1],
                only_b=counts[-1],
                ties=counts[0],
                contribution=(counts[1] - counts[-1]) / slots,
            )
        )
    return dict(lift=sum(boards) / len(rows), parts=parts), boards


def audit(folder, pin):
    start = read(folder / "start.json", START)
    done = read(folder / "DONE.json", pin)
    files, result, seconds = (done.pop(k) for k in ("files", "result", "seconds"))
    if (
        done != start
        or start["source"] != dict(head=HEAD, dirty=False)
        or start["workers"] != 8
        or start["declaration_sha256"] != panel.declaration()
        or start["design"] != panel.DESIGN
        or not math.isfinite(seconds)
        or seconds <= 0
    ):
        raise ValueError("invalid manifest")
    seeds = range(15830000, 15831024)
    if set(files) != {f"{seed}.json" for seed in seeds}:
        raise ValueError("incomplete panel")
    rows = []
    for seed in seeds:
        name = f"{seed}.json"
        row = read(folder / name, files[name])
        for f in filter(lambda x: x is not None, row["forks"]):
            validate(f)
        rows.append(row)
    if panel.summary(rows) != result:
        raise ValueError("summary drift")
    breakdown = {}
    for a, b in (*panel.PAIRS, ("zero", "t12s")):
        key = f"{a}-{b}"
        part, boards = contrast(rows, a, b)
        if (a, b) in panel.PAIRS:
            lift = part["lift"]
            lcb = max(-1.0, lift - NormalDist().inv_cdf(0.975) * max(0.25, stdev(boards)) / 32)
            if result["tests"][key] != dict(lift=lift, lcb=lcb, passed=lift >= 0.01 and lcb > 0):
                raise ValueError("gate drift")
        breakdown[key] = part
    return dict(start=START, done=pin, result=result, slots=4096, no_fork=4096 - result["forks"], descriptive=breakdown)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), allow_nan=False))
