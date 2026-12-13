"""Secondary stop diagnostic for #329 and #367. See #172 comment 7669513137."""

from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import NormalDist, stdev
import sys

DISCOVERY = "0dfae1c2c2e7f23c6095276ad4460c604a4ab013f66af7371688639b24675321"
AUDIT = "28bfafa06b17aa470d8b1dcbd53f8244973372f9a607a791402e06a8cb48c193"
START = "7b4103b83c67bbd61e40ce922299d1d72f95282c1aebc396bbbfe5115b98eab6"


def read(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"changed {path.name}")
    return json.loads(raw)


def interval(values):
    lift = sum(values) / (4 * len(values))
    radius = NormalDist().inv_cdf(0.975) * stdev(values) / (4 * len(values) ** 0.5)
    return dict(net=sum(values), lift=lift, low=lift - radius, high=lift + radius)


def summarize(rows, arms):
    """Freeze reference and zero decisions before scoring any third alternative."""
    third = next(k for k in arms if k not in ("zero", "t12s"))
    buckets = ("stop", "reverse", "other", "stop_first_round", "stop_later", "all")
    boards = {key: [] for key in buckets}
    for row in rows:
        counts = {key: Counter() for key in buckets}
        for seat, f in enumerate(row["forks"]):
            if f is None:
                continue
            stops = dict(zip(arms, (m == "end_turn" for m in f["moves"]), strict=True))
            wins = {k: int(f["outcomes"][k]["winner"] == seat) for k in arms}
            keys = ["all"]
            if stops["t12s"] and not stops["zero"]:
                keys.extend(["stop", "stop_first_round" if f["turn"] < 44 else "stop_later"])
            elif stops["zero"] and not stops["t12s"]:
                keys.append("reverse")
            else:
                keys.append("other")
            for key in keys:
                c = counts[key]
                c["slots"] += 1
                c["stops"] += int(stops[third])
                for a in ("t12s", third):
                    c[a] += wins[a] - wins["zero"]
        for key in buckets:
            boards[key].append(counts[key])
    result = {}
    for key, cluster in boards.items():
        result[key] = dict(
            slots=sum(c["slots"] for c in cluster),
            third_stops=sum(c["stops"] for c in cluster),
            **{a + "_minus_zero": interval([c[a] for c in cluster]) for a in ("t12s", third)},
        )
    return result


def report(folder, done_pin, audit_path, audit_pin):
    discovery = done_pin == DISCOVERY
    if discovery and audit_pin != AUDIT:
        raise ValueError("wrong discovery audit")
    done = read(folder / "DONE.json", done_pin)
    audit = read(audit_path, audit_pin)
    if not discovery:
        from scripts.joint_mean_audit import audit as verify

        if verify(folder, START, done_pin) != audit:
            raise ValueError("audit mismatch")
    if audit["result"] != done["result"]:
        raise ValueError("wrong result")
    first = 15700000 if discovery else 15850000
    rows = [read(folder / f"{i}.json", done["files"][f"{i}.json"]) for i in range(first, first + 1024)]
    third = "native" if discovery else "mean"
    arms = ("t12s", "native", "zero") if discovery else ("t12s", "zero", "mean")
    parts = summarize(rows, arms)
    t = parts["all"]["t12s_minus_zero"]["lift"]
    a = parts["all"][third + "_minus_zero"]["lift"]
    tests = done["result"]["tests"]
    if (
        parts["all"]["slots"] != done["result"]["forks"]
        or a - t != tests[third + "-t12s"]["lift"]
        or (discovery and (-t != tests["zero-t12s"]["lift"] or -a != tests["zero-native"]["lift"]))
        or (not discovery and a != tests["mean-zero"]["lift"])
    ):
        raise ValueError("contrast mismatch")
    replicated = None if discovery else all(parts["stop"][k + "_minus_zero"]["low"] > 0 for k in ("t12s", "mean"))
    return dict(
        done=done_pin,
        audit=audit_pin,
        denominator=4096,
        third=third,
        diagnostic_only=True,
        replicated=replicated,
        breakdown=parts,
    )


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]), allow_nan=False))
