"""Recompute Mini offline recording comparisons #607 and #576 with NumPy.

Both use 6ee834b main paths in instrumented builds, one nice19 Cython
worker, FP32 Accelerate and single math threads. R16 compares global,
#562 packed, then #607 balanced setup on four mirrored self boards.
R19 compares main with #576, both using #596 views/board and one tight
Greedy child. Different workloads and row selectors. Never multiply ratios.
Rates include writer time. Intervals cover play including capture only.
No new games. The fixture is a pinned extract, not the full archives.
"""

import ast
from collections import Counter
import gzip
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

R16 = "r16now2250"
R19 = "mixmain2157"
REF = "record596-1723"
SEALS = {
    R16: "32926ae48398fdc91ec9d6613a95f2862ccc174dadb7db8902e8fac64b1b3776",
    R19: "4f96c2052c5d5f244d5b4a261c2fab019bf8d2cec6a75e5130c3868b932b2975",
    REF: "8234300bfd22d587fa6196132122318d3d714c905a2e6dee3b29710f6132db6c",
}
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/openhex/vpto_offline.json.gz"
PIN = "d931d5d1dec85aaedec5c38a75c66913298a34d5f032769677bbe57a719bf5e8"
BOARDS = (21500000, 21500001, 21500004, 21500005)
ARMS = ("main", "native")


def require(ok, key):
    if not ok:
        raise ValueError(key)


def capture(root):
    """Rebuild from the three original sealed directories. No input code executed."""
    for folder, pin in SEALS.items():
        base = root / folder
        manifest = (base / "SHA256SUMS").read_bytes()
        require(sha256(manifest).hexdigest() == pin, folder)
        for entry in manifest.decode().splitlines():
            h, name = entry.split("  ./", 1)
            require(sha256((base / name).read_bytes()).hexdigest() == h, name)
    short = (root / R16 / "log").read_text().splitlines()
    mixed = (root / R19 / "log").read_text().splitlines()
    require(mixed[-1] == "PASS", "mixed completion")
    records = []
    for n in range(2):
        stem = f"smoke-{n:04d}"
        for folder in [root / R19 / a for a in ARMS] + [root / REF / "views"]:
            rec = json.loads((folder / "ok" / f"{stem}.json").read_text())
            for key, digest in rec["sha256"].items():
                sub = folder / "search" if key.startswith("search.") else folder
                path = sub / (stem + "." + key.removeprefix("search."))
                require(sha256(path.read_bytes()).hexdigest() == digest, key)
            with gzip.open(folder / f"{stem}.games.jsonl.gz") as stream:
                games = [
                    {k: v for k, v in json.loads(line).items() if k not in ("play_s", "rows_s", "total_s")}
                    for line in stream
                ]
            records.append([rec, games])
    return json.dumps(
        dict(
            seals=SEALS,
            short=[l for l in short if l.startswith(("GAME ", "WRITE "))],
            mixed=[l for l in mixed if l.startswith(("game ", "writer "))],
            records=records,
        ),
        sort_keys=True,
    ).encode()


def load():
    raw = gzip.decompress(FIXTURE.read_bytes())
    require(sha256(raw).hexdigest() == PIN, "extract")
    return json.loads(raw)


def healthy(g):
    require(
        g["healthy"] and not any(g.get(k) for k in ("crash", "plugin_errors", "rejected", "truncated", "skip")),
        "health",
    )


def seconds(v):
    x = float(v)
    require(math.isfinite(x) and x > 0, "time")
    return x


def self_play(lines):
    games = {}
    writes = {}
    baseline = {}
    archives = []
    for line in lines:
        if line.startswith("WRITE "):
            _, rep, arm, dt, hashes = line.split(" ", 4)
            key = int(rep), int(arm)
            require(key not in writes, "duplicate write")
            writes[key] = seconds(dt)
            archives.append(ast.literal_eval(hashes))
            continue
        g = json.loads(line.removeprefix("GAME "))
        key = g["rep"], g["arm"], g["seed"]
        require(key not in games, "duplicate game")
        healthy(g["game"])
        require(g["game"]["seed"] == g["seed"] and g["game"]["lineup"] == "self", "self")
        parity = (g["rows"], g["replay"], g["book"], g["game"]["rows"], g["game"]["final_points"])
        require(baseline.setdefault(g["seed"], parity) == parity, "row, replay or trade bookkeeping drift")
        games[key] = seconds(g["wall"])
    expected = set(itertools.product(range(2), range(3), BOARDS))
    require(games.keys() == expected | {(-1, a, BOARDS[0]) for a in range(3)}, "self schedule")
    require(writes.keys() == set(itertools.product(range(2), range(3))), "self writers")
    require(all(a == archives[0] and set(a) == {"npz", "json", "replays.jsonl.gz"} for a in archives), "self archives")
    times = [[sum(games[r, a, s] for r in range(2)) for a in range(3)] for s in BOARDS]
    return times, [sum(writes[r, a] for r in range(2)) for a in range(3)], [8, 2 * sum(v[3] for v in baseline.values())]


def mixed(data):
    records = data["records"]
    require(len(records) == 6, "shards")
    games = []
    for n in range(2):
        triples = records[3 * n : 3 * n + 3]
        ref, rows = triples[-1]
        require([g["seed"] for g in rows] == list(range(22500000 + n * 10, 22500010 + n * 10)), "smoke seeds")
        for rec, group in triples:
            require(rec["number"] == n and rec["split"] == "smoke" and rows == group, "game metadata")
            for k in ("npz", "replays.jsonl.gz", "search.npz", "search.jsonl.gz"):
                require(rec["sha256"][k] == ref["sha256"][k], k)
        for g in rows:
            healthy(g)
            require(set(map(int, g["gs_runtimes"])) == {i for i, x in enumerate(g["seats"]) if x == "gs"}, "GS seats")
            for runtime in g["gs_runtimes"].values():
                require(
                    runtime["backend"] == "accel-fp32" and runtime["accelerate"] and runtime["threads"] == 1,
                    "GS runtime",
                )
        games.extend(rows)
    play = {}
    writes = {}
    for line in data["mixed"]:
        if line.startswith("writer "):
            _, n, a, t = line.split()
            require((int(n), a) not in writes, "duplicate writer")
            writes[int(n), a] = seconds(t)
            continue
        _, seed, a, label, t, _, _, actions, value, search, digest = line.split()
        i = int(seed) - 22500000
        require(0 <= i < 20 and (i, a) not in play, "duplicate or invalid board")
        g = games[i]
        require(
            [label, int(actions), int(value), int(search), digest]
            == [g[k] for k in ("lineup", "actions", "rows", "search_rows", "replay_sha256")],
            "game log",
        )
        play[i, a] = seconds(t)
    require(list(play) == [(i, a) for i in range(20) for a in ARMS[:: (-1) ** (i + i // 10)]], "AB/BA schedule")
    require(list(writes) == [(n, a) for n in range(2) for a in ARMS[:: (-1) ** n]], "writer schedule")
    labels = [g["lineup"] for g in games]
    require(Counter(labels) == dict(self=10, gs3=6, mix_gs2=2, mix_crl2=2), "mix")
    return (
        [[play[i, a] for a in ARMS] for i in range(20)],
        [writes[0, a] + writes[1, a] for a in ARMS],
        [20, sum(g["rows"] for g in games), sum(g["search_rows"] for g in games)],
        labels,
    )


def report():
    import numpy as np

    data = load()
    require(data["seals"] == SEALS, "source")
    for name in ("R16", "R19"):
        if name == "R16":
            times, writes, counts = self_play(data["short"])
            times = np.asarray(times)
            draws = times[np.array(list(itertools.product(range(4), repeat=4)))].sum(axis=1)
            print("R16 global / packed / balanced")
        else:
            times, writes, counts, labels = mixed(data)
            times = np.asarray(times)
            rng = np.random.default_rng(2035)
            draws = np.zeros((20000, 2))
            print("R19 main / native with #596 on both")
            for label in sorted(set(labels)):
                ids = np.flatnonzero(np.asarray(labels) == label)
                cell = times[rng.choice(ids, (len(draws), len(ids)))].sum(axis=1)
                draws += cell
                print(
                    label,
                    len(ids),
                    "games/s excluding writer",
                    len(ids) / times[ids].sum(axis=0),
                    "paired ratio 95% CI",
                    np.percentile(cell[:, 0] / cell[:, 1], [2.5, 97.5]).round(4),
                )
        elapsed = times.sum(axis=0)
        wall = elapsed + writes
        for count, unit in zip(counts, ("games", "value rows", "search rows")):
            print(count, unit, "per second including writer", count / wall)
        for i, j in itertools.combinations(range(len(wall)), 2):
            print(
                i,
                "to",
                j,
                "including writer",
                round(float(wall[i] / wall[j]), 4),
                "play",
                round(float(elapsed[i] / elapsed[j]), 4),
                "paired play 95% CI",
                np.percentile(draws[:, i] / draws[:, j], [2.5, 97.5]).round(4),
            )
        print("further wall reduction for 2x vs main (%)", round(float(100 * (1 - wall[0] / (2 * wall[-1]))), 2))


if __name__ == "__main__":
    report()
