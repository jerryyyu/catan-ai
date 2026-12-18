"""Recompute the offline R14 comparison from #508, comment 7830585502.

Run with Python + NumPy. No network, weights, game generation or native build.
Producer 6ee834b, Mini arm64, serial Cython, four counted LocalTable seats,
DEV 21500000..7. Arms 0 stock, 2 lazy U158 + FP64 prebuilt QKV + race,
board and D1 filters, 5 adds e956ae48 road reuse. Each process plays twice.
Cold is launch to first reply including imports and preload (warm filesystem).
Warm is pooled CountedBridge.decide on the repeat. Wall includes game creation
and checks. No HTTP. Shadow run stopped under memory pressure after verification.
Only its eight verification records are used. Hashes attest to captured bytes,
not an independent reproduction of model predictions or machine conditions.
"""

import gzip
import hashlib
import json
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/openhex/r14_latency.json.gz"
PINS = {
    "r14serial-2348": "ff3758ae32f847518f0ccd9796743097c53400c57e9ccda44b23c420d6fd547f",
    "r14warm-2345": "db4b9c1074790f067614fe032e29b76d753b4fe943c270dccb9de5f6a34f09b0",
}
ARMS = (0, 2, 5)
BOARDS = range(8)
TIMED = ["rc", "ladder.reference", "plan"] + [
    f"{kind}_{k}_{i}.json" for kind in ("warm", "fresh") for k in ARMS for i in BOARDS
]
SHADOW = ["meta3.json"] + [f"-1_3_{i}.json" for i in BOARDS]


def require(ok, what):
    if not ok:
        raise ValueError(what)


def verify(bundle):
    """Read only the allowlisted subset. Never open paths supplied by a receipt."""
    require(bundle.keys() == PINS.keys(), "unexpected runs")
    for (run, pin), files in zip(PINS.items(), (TIMED, SHADOW), strict=True):
        data = bundle[run]
        require(data.keys() == set(files) | {"SHA256SUMS"}, run)
        manifest = data["SHA256SUMS"]
        require(hashlib.sha256(manifest.encode()).hexdigest() == pin, "manifest " + run)
        sums = {name: sha for sha, name in (line.split("  ./", 1) for line in manifest.splitlines())}
        for name in files:
            require(hashlib.sha256(data[name].encode()).hexdigest() == sums[name], name)


def capture(root):
    """Rebuild the fixture from local receipt directories, after full seal checks."""
    bundle = {
        run: {f: (root / run / f).read_bytes().decode() for f in ["SHA256SUMS", *files]}
        for run, files in zip(PINS, (TIMED, SHADOW), strict=True)
    }
    verify(bundle)
    return gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0)


def load():
    bundle = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    verify(bundle)
    timed, shadow = (bundle[k] for k in PINS)
    require(timed["rc"].strip() == "0", "serial run incomplete")
    refs = [json.loads(line) for line in timed["ladder.reference"].splitlines()]
    require(len(refs) == 8, "board count")
    meta = json.loads(shadow["meta3.json"])
    require(
        meta[0] == 3 and meta[2] == "cython" and meta[4]["accelerate"] and set(meta[1].values()) == {"1"}, "runtime"
    )
    data = {k: [] for k in ARMS}
    pids = set()
    for i, (seed, digest, base, phases) in enumerate(refs):
        check = json.loads(shadow[f"-1_3_{i}.json"])
        require(seed == 21500000 + i and check["arm"] == 3 and min(check["counts"]) > 0, "verification")
        require(
            base["policy"] == "planner_hybrid_158k_d12" and base["tiles_dtype"] == base["setup_dtype"] == "float64",
            "release",
        )
        for k in ARMS:
            cold, warm = (json.loads(timed[f"{kind}_{k}_{i}.json"]) for kind in ("fresh", "warm"))
            pids.add(cold["pid"])
            require(cold["pid"] == warm["pid"] and cold["arm"] == warm["arm"] == k, "process")
            require(cold["meta"] == [k, *meta[1:3], *(meta[3:] if k else ["stock", None])], "kernel")
            for row in (cold, warm, check):
                require(row["i"] == i and row["seed"] == seed and row["replay"] == digest, "replay")
                require([p for p, _ in row["samples"]] == phases, "phase order")
                kernel = "accelerate" if row["arm"] else "numpy"
                require(row["info"] == dict(base, tiles_kernel=kernel, setup_kernel=kernel), "identity")
                transfer = row["transfers"]
                require(
                    transfer == check["transfers"] and transfer["transferred"] == transfer["serialized"] > 0,
                    "view transfers",
                )
            require(cold["usage"] == warm["usage"] and cold["stats"] == warm["stats"], "repeat")
            if k:
                require(
                    warm["usage"] == check["usage"] and len(check["usage"]) == 4 and min(check["usage"]) > 0,
                    "native calls",
                )
            if k == 5:
                require(warm["stats"][0]["hits"] > 0, "road cache")
            data[k].append((cold, warm))
    require(len(pids) == 24, "expected fresh processes")
    return data


def pooled(boards, draws):
    """Pool decisions with integer board multiplicities, linear quantiles."""
    import numpy as np

    times = np.concatenate(boards)
    order = times.argsort()
    times = times[order]
    ids = np.repeat(np.arange(len(boards)), list(map(len, boards)))[order]
    result = []
    for weights in draws:
        ends = np.cumsum(weights[ids])
        pos = (ends[-1] - 1) * np.array([0.50, 0.95, 0.99])
        lo = pos.astype(int)
        hi = np.ceil(pos).astype(int)
        a = times[ends.searchsorted(lo + 1)]
        b = times[ends.searchsorted(hi + 1)]
        result.append(a + (b - a) * (pos - lo))
    return np.array(result)


def report():
    import numpy as np

    data = load()
    draws = np.vstack([np.ones((1, 8), int), np.random.default_rng(1735).multinomial(8, [0.125] * 8, 5000)])
    cold_draws = np.random.default_rng(508).integers(8, size=(20000, 8))

    def interval(values):
        return np.percentile(values, [2.5, 97.5], axis=0).round(3).tolist()

    metrics = {}
    for k, pairs in data.items():
        cold = np.array([c["first_ms"] for c, _ in pairs])
        warm = pooled([[ms for _, ms in w["samples"]] for _, w in pairs], draws)
        rate = 8 / (draws @ np.array([w["wall"] for _, w in pairs]))
        metrics[k] = (cold, warm, rate)
        print(
            k,
            "games/s",
            round(float(rate[0]), 4),
            "cold ms p50/95/99",
            np.percentile(cold, [50, 95, 99]).round(3),
            "warm ms",
            warm[0].round(3),
        )
        phases = {}
        for _, w in pairs:
            for p, t in w["samples"]:
                phases.setdefault(p, []).append(t)
        for p, v in sorted(phases.items()):
            print(" ", p, len(v), np.percentile(v, [50, 95, 99]).round(3))
    for a, b in [(0, 2), (0, 5), (2, 5)]:
        c, w, r = metrics[a]
        d, x, s = metrics[b]
        gain = 100 * (1 - x / w)
        speed = s / r
        print(
            a,
            "to",
            b,
            "speed",
            round(float(speed[0]), 3),
            interval(speed[1:]),
            "warm saving %",
            gain[0].round(2),
            "95% CI",
            interval(gain[1:]),
            "paired median cold saving ms",
            round(float(np.median(c - d)), 3),
            interval(np.median((c - d)[cold_draws], axis=1)),
        )


if __name__ == "__main__":
    report()
