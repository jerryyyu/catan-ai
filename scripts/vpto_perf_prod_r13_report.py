"""Run python -m scripts.vpto_perf_prod_r13_report with NumPy.

Mini, 6ee834b, offline solo API with scripted human. Cold includes process
startup, imports, prebuilt kernels, model loading, checks and IPC through
first bot completion (warm filesystem). Warm measures observation, choice,
application and copy. Wall includes game setup and human play. No HTTP.
Three rotated cycles per warm board, one active worker at a time.
0 stock, 2 lazy U158 and FP64 QKV, 5 adds per-game road reuse.
"""

import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path

from scripts.vpto_perf_prod_r14_report import pooled, require

FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/openhex/r13_latency.json.gz"
WARM = "solo508-2335"
COLD = "solo508-cold2337"
ARMS = (0, 2, 5)
BOARDS = range(8)
CYCLES = range(3)
PINS = {
    WARM: "6093bb091e513d0bbc81e3ec12a3817dc68fe1ddb47eb223971fea0bb8e11da9",
    COLD: "6b5263c92c79337ecaf245756d27090d01c859748adfd4c3cad14fcff1fea491",
}
FILES = {
    WARM: [
        "rc",
        "solo.reference",
        "plan",
        *[f"meta{k}.json" for k in (*ARMS, 3)],
        *[f"-1_3_{i}.json" for i in BOARDS],
        *[f"{c}_{k}_{i}.json" for c in CYCLES for k in ARMS for i in BOARDS],
    ],
    COLD: ["rc", "plan", *[f"fresh_{k}_{i}.json" for k in ARMS for i in BOARDS]],
}


def verify(bundle):
    require(bundle.keys() == PINS.keys(), "receipts")
    for run, pin in PINS.items():
        files = bundle[run]
        require(files.keys() == set(FILES[run]) | {"SHA256SUMS"}, "file list")
        manifest = files["SHA256SUMS"]
        require(hashlib.sha256(manifest.encode()).hexdigest() == pin, "manifest")
        hashes = {f: h for h, f in (line.split("  ./", 1) for line in manifest.splitlines())}
        for name in FILES[run]:
            require(hashlib.sha256(files[name].encode()).hexdigest() == hashes[name], name)
        require(files["rc"].strip() == "0", "exit")


def capture(root):
    bundle = {
        run: {f: (root / run / f).read_bytes().decode() for f in ["SHA256SUMS", *names]} for run, names in FILES.items()
    }
    verify(bundle)
    return gzip.compress(json.dumps(bundle, sort_keys=True).encode(), mtime=0)


def load():
    bundle = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    verify(bundle)
    return validate(bundle)


def validate(bundle):
    warm, cold = bundle[WARM], bundle[COLD]
    refs = [json.loads(line) for line in warm["solo.reference"].splitlines()]
    require(len(refs) == 8, "board count")
    meta = {k: json.loads(warm[f"meta{k}.json"]) for k in (*ARMS, 3)}
    for k, (arm, limits, engine, tag, native) in meta.items():
        require(k == arm and engine == "cython" and len(limits) == 4 and set(limits.values()) == {"1"}, "runtime")
        if k:
            require(native["accelerate"] and [tag, native] == meta[3][3:], "binary")
    data = {k: [] for k in ARMS}
    fresh = set()
    workers = {k: set() for k in ARMS}
    for i, (seed, digest, base, phases) in enumerate(refs):
        shadow = json.loads(warm[f"-1_3_{i}.json"])
        require(seed == 21500000 + i and shadow["arm"] == 3 and min(shadow["counts"]) > 0, "verification")
        require(
            base["policy"] == "planner_hybrid_158k" and base["tiles_dtype"] == base["setup_dtype"] == "float64",
            "identity",
        )
        for k in ARMS:
            one = json.loads(cold[f"fresh_{k}_{i}.json"])
            repeats = [json.loads(warm[f"{c}_{k}_{i}.json"]) for c in CYCLES]
            fresh.add(one["pid"])
            workers[k].update(w["pid"] for w in repeats)
            require(one["meta"] == meta[k] and 0 < one["ready_ms"] < one["first_ms"] < math.inf, "cold")
            for r in [shadow, one, *repeats]:
                require(r["seed"] == seed and r["i"] == i and r["replay"] == digest, "replay")
                require(r is shadow or r["arm"] == k, "arm")
                require([p for p, _ in r["samples"]] == phases, "phase order")
                require(all(0 < t < math.inf for _, t in r["samples"]) and 0 < r["wall"] < math.inf, "duration")
                if r["arm"]:
                    require(r["info"] == dict(base, tiles_kernel="accelerate", setup_kernel="accelerate"), "kernels")
                    require(r["usage"] == shadow["usage"] and min(r["usage"]) > 0, "usage")
                else:
                    require(r["info"] == base, "stock")
                if r["arm"] in (3, 5):
                    require(r["stats"] == shadow["stats"] and r["stats"][0]["hits"] > 0, "roads")
            data[k].append((one, repeats))
    require(
        len(fresh) == 24 and all(len(x) == 1 for x in workers.values()) and len(set.union(*workers.values())) == 3,
        "workers",
    )
    # The Mini monotonic clock is shared across workers. Check actual
    # serial execution, including transitions between boards and cycles.
    orders = list(itertools.permutations(ARMS))
    end = 0
    for c in CYCLES:
        for i in BOARDS:
            order = orders[i % len(orders)]
            for k in order[c:] + order[:c]:
                game = data[k][i][1][c]
                require(game["play_started"] >= end, "rotation")
                end = game["play_started"] + game["wall"]
    return data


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
        warm = pooled([[ms for game in w for _, ms in game["samples"]] for _, w in pairs], draws)
        rate = 24 / (draws @ np.array([sum(game["wall"] for game in w) for _, w in pairs]))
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
        for w in (game for _, games in pairs for game in games):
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
