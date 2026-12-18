"""Offline R19 LocalTable timing, Mini arm64. Run with Python and NumPy.

Six matched DEV boards, two Cython workers, one math thread. Arm 0 stock,
4 combined FP64 with sparse offer memo and lazy native U158, 7 adds native
v3 feature extension and road reuse. The identity field describes the
underlying NumPy seat. Accelerated arms wrap its forward methods separately.
Wall includes pre/post GC but excludes loading. Time CountedBridge.decide
after four policies are loaded, including first decisions and instrumentation.
Events are local. No HTTP, live ladder, process-cold or strength estimate.
"""

from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

ARMS = (0, 4, 7)
SEEDS = range(21500000, 21500006)
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/openhex/r19_latency.json.gz"
SEAL = "46f4ee53b1c8c4f17f84b53623fbfc43a152c87077127991fa3b5116667b3190"
PIN = "fa8bd619cf024b2086846450c7b8ec036da18cdc6ff46ad45e2cb2cf191238d8"
MATCH = "replay rankings offer_counts vh_counts rows ta p1x p1y n seats stats binary".split()
KEEP = MATCH + "seed fast samples limits effective identity audit calls hits memo wall cleanup prep load".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def capture(root):
    """Extract only timings, aggregate counters, seat order and hashes from the original Mini receipt."""
    manifest = (root / "SHA256SUMS").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == SEAL, "manifest")
    hashes = {name: h for h, name in (line.split("  ./", 1) for line in manifest.decode().splitlines())}

    def read(name):
        data = (root / name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == hashes.get(name), name)
        return data

    require(read("rc").strip() == b"0", "unfinished")
    log = read("log").decode().splitlines()
    workers = {}
    records = []
    for seed in SEEDS:
        order = [int(line.split()[1]) for line in log if line.startswith(f"{seed} ")]
        require(sorted(order) == list(ARMS), "order")
        for arm in order:
            r = json.loads(read(f"{seed}-{arm}.json"))
            require((r["seed"], r["fast"]) == (seed, arm), "index")
            row = {k: r[k] for k in KEEP}
            row["worker"] = workers.setdefault(r["pid"], len(workers))
            records.append(row)
    return json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def load():
    raw = gzip.decompress(FIXTURE.read_bytes())
    require(hashlib.sha256(raw).hexdigest() == PIN, "fixture")
    return json.loads(raw)


def validate(records):
    require(len(records) == 18, "size")
    require({r["worker"] for r in records} == {0, 1}, "worker count")
    orders = set()
    groups = {k: [] for k in ARMS}
    identity = dict(tiles_dtype="float64", setup_dtype="float64", tiles_kernel="numpy", setup_kernel="numpy")
    for i, seed in enumerate(SEEDS):
        triple = records[3 * i : 3 * i + 3]
        first = triple[0]
        order = tuple(r["fast"] for r in triple)
        require(sorted(order) == list(ARMS), "arms")
        orders.add(order)
        for r in triple:
            arm = r["fast"]
            require(r["seed"] == seed and r["worker"] == first["worker"], "pair")
            require(r["identity"] == r["effective"] == identity, "precision")
            require(len(r["limits"]) == 4 and set(r["limits"].values()) == {"1"}, "threads")
            for key in MATCH:
                require(r[key] == first[key], key)
            require(len(r["samples"]) == len(r["seats"]) and set(r["seats"]) == set(range(4)), "seats")
            require([p for p, _ in r["samples"]] == [p for p, _ in first["samples"]], "phase")
            require(all(math.isfinite(t) and t > 0 for _, t in r["samples"]), "decision time")
            require(all(math.isfinite(r[k]) and r[k] > 0 for k in ("wall", "prep", "cleanup", "load")), "duration")
            require(len(r["calls"]) == 4 and all((n > 0 if arm else n == 0) for n in r["calls"]), "native U158")
            require((r["audit"].get("native_calls", 0) > 0) == (arm == 7), "native features")
            groups[arm].append(r)
        for key in ("memo", "hits", "calls"):
            require(groups[4][-1][key] == groups[7][-1][key], key)
    require(len(orders) == 6, "order balance")
    return groups


def paired_p95(games, weights):
    """Linear percentile on a pooled sample, repeating whole boards."""
    import numpy as np

    pairs = sorted((t, i) for i, g in enumerate(games) for _, t in g["samples"])
    times = np.array([t for t, _ in pairs])
    ids = np.array([i for _, i in pairs])
    result = []
    for freq in weights:
        c = np.cumsum(freq[ids])
        pos = 0.95 * (c[-1] - 1)
        lo, hi = np.searchsorted(c, [math.floor(pos) + 1, math.ceil(pos) + 1])
        result.append(times[lo] + (times[hi] - times[lo]) * (pos - math.floor(pos)))
    return np.asarray(result)


def report(records):
    import numpy as np

    groups = validate(records)
    # All 6**6 ordered draws, compressed to board multiplicities with exact frequencies.
    counts = Counter(tuple(draw.count(i) for i in range(6)) for draw in itertools.product(range(6), repeat=6))
    weights = np.asarray(list(counts))

    def interval(values):
        return np.percentile(np.repeat(values, list(counts.values())), [2.5, 97.5]).tolist()

    result = {"arms": {}, "changes": {}}
    rates = {}
    tails = {}
    for arm, games in groups.items():
        samples = [pair for r in games for pair in r["samples"]]
        cost = np.array([r["wall"] + r["prep"] + r["cleanup"] for r in games])
        rates[arm] = 6 / (weights @ cost)
        tails[arm] = paired_p95(games, weights)
        quantiles = {}
        for phase in ["all", *sorted({p for p, _ in samples})]:
            values = [t for p, t in samples if phase == "all" or p == phase]
            quantiles[phase] = dict(n=len(values), ms=np.percentile(values, [50, 95, 99]).tolist())
        result["arms"][arm] = dict(games_per_worker_second=6 / cost.sum(), p50_p95_p99=quantiles)
    for old, new in itertools.combinations(ARMS, 2):
        a, b = (result["arms"][i] for i in (old, new))
        result["changes"][f"{old}->{new}"] = dict(
            speedup=b["games_per_worker_second"] / a["games_per_worker_second"],
            speedup_ci=interval(rates[new] / rates[old]),
            p95_reduction_pct=100 * (1 - b["p50_p95_p99"]["all"]["ms"][1] / a["p50_p95_p99"]["all"]["ms"][1]),
            p95_reduction_ci=interval(100 * (1 - tails[new] / tails[old])),
        )
    return result


if __name__ == "__main__":
    print(json.dumps(report(load()), indent=2))
