"""Verify sealed #375 outcomes. Same-first refers to the actual action, including arguments."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import NormalDist, stdev
import sys

from catan_ai.power import check_design

HEAD = "e43d8b437213dce0ab7296f27a891d51343790a6"
SPEC = "e8e7de16ed4bb0fa4367e66b416d27fae8ce5265da30caeb72ef5c8dd9a3d2f1"
ARMS = ("raw", "calibrated", "blend")
WEIGHTS = {
    "checkpoints/u158.npz": "0f60c29f02fcf25a9c4444062bb6394ca7e14bf879ae4e3652a20c18e653c7b4",
    "checkpoints/value_tiles_va_p1.npz": "6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655",
    "checkpoints/value_tiles_va_t12s.npz": "ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e",
    "runs/u500.npz": "2fa818736f1d090885598becaba1d6a123f37f5eb6695babd7c6e0f9c2c20e71",
    "runs/u500.meta.json": "acd3b64e1ac87b767a4d61eb74b304dcd82fc8bfd05c5d594660e7ce99b6b481",
    "runs/tuned/DONE.json": "0ddcbe7ea07ac750d4c79776bb6dc0c0ec28df7a4e50e59b995c4376005ab426",
    "runs/tuned/critics.pt": "b432772ae32619860997832f899fa79e3155b179aa8baa9a133d6fa6cc8fb886",
}


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"changed {path.name}")
    return json.loads(raw)


def manifest(parameters):
    spec = read(Path(__file__).resolve().parents[1] / "experiments/joint-172-nine-panel.json", SPEC)
    spec.pop("seeds")
    return dict(
        source=dict(head=HEAD, dirty=False),
        workers=8,
        design=spec,
        backend="cython",
        power=check_design(spec),
        declaration=SPEC,
        parameters=parameters,
        weights=WEIGHTS,
        release=[
            "u158",
            WEIGHTS["checkpoints/u158.npz"],
            "00453f286a71ed2fb2d01a4b2bac16487a4b6b763ea1414fc328ed5c0092181a",
        ],
        flags=dict.fromkeys(
            (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
                "CATAN_TILES_ACCEL",
            ),
            "1",
        ),
    )


def validate(f, seat, turns):
    g, p, m, n = f["groups"], f["plan_groups"], f["moves"], f["lengths"]
    if (
        f["seat"] != seat
        or not 0 <= f["turn"] <= turns
        or set(f["outcomes"]) != set(ARMS)
        or any(len(a) != 3 for a in (g, p, m, n))
        or not 2 <= len(set(p)) == f["unique"] <= 3
    ):
        raise ValueError("invalid fork")
    for a in (g, p):
        if any(type(j) is not int or j != a.index(j) for j in a):
            raise ValueError("invalid group")
    outcomes = [f["outcomes"][k] for k in ARMS]
    for i, o in enumerate(outcomes):
        if (
            type(o["winner"]) is not int
            or o["winner"] not in range(4)
            or o["turns"] < f["turn"]
            or type(n[i]) is not int
            or n[i] < 0
            or (n[i] == 0) != (m[i] == "end_turn")
            or not m[i]
            or m[i] != m[g[i]]
            or g[i] != g[p[i]]
            or n[i] != n[p[i]]
            or o != outcomes[p[i]]
        ):
            raise ValueError("inconsistent plan")
        if m[i] in ("end_turn", "buy_development") and (n[i] > 1 or p[i] != m.index(m[i])):
            raise ValueError("invalid stop or purchase")
        if n[i] == 1 and any(n[j] == 1 and g[i] == g[j] and p[i] != p[j] for j in range(i)):
            raise ValueError("identical single moves")
    return [int(o["winner"] == seat) for o in outcomes]


def audit(folder, start_pin, done_pin, parameters):
    start = read(folder / "start.json", start_pin)
    done = read(folder / "DONE.json", done_pin)
    files, result, seconds = (done.pop(k) for k in ("files", "result", "seconds"))
    binary = start["binaries"]
    if (
        done != dict(start, start=start_pin)
        or not 0 < seconds < math.inf
        or start != dict(manifest(parameters), binaries=binary)
        or binary.get("engine_backend") != sha256(b"cython").hexdigest()
        or not {"engine_binary", "scoring_binary", "tiles_binary"} <= binary.keys()
        or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in [parameters, *binary.values()])
    ):
        raise ValueError("invalid manifest")
    seeds = range(15900000, 15902048)
    if set(files) != {f"{i}.json" for i in seeds}:
        raise ValueError("inventory")
    visited = eligible = forks = continuations = 0
    parts = {k: defaultdict(Counter) for k in ARMS[:2]}
    boards = {k: [] for k in parts}
    for seed in seeds:
        name = f"{seed}.json"
        r = read(folder / name, files[name])
        if r["seed"] != seed or r["winner"] not in range(4) or len(r["forks"]) != 4 or not 0 < r["seconds"] < math.inf:
            raise ValueError("invalid board")
        delta = Counter()
        for seat, (v, c, f) in enumerate(zip(r["visits"], r["menus"], r["forks"], strict=True)):
            if any(type(i) is not int or i < 0 for i in (v, c)) or (c and not v) or (f is not None and not c):
                raise ValueError("invalid counts")
            visited += bool(v)
            eligible += bool(c)
            if f is None:
                continue
            wins = validate(f, seat, r["turns"])
            forks += 1
            continuations += f["unique"]
            for i, k in enumerate(parts):
                kind = (
                    "same_plan"
                    if f["plan_groups"][i] == f["plan_groups"][2]
                    else "changed_suffix"
                    if f["groups"][i] == f["groups"][2]
                    else "changed_first"
                )
                diff = wins[2] - wins[i]
                delta[k] += diff
                parts[k][kind][diff] += 1
        for k in parts:
            boards[k].append(delta[k] / 4)
    tests = {}
    detail = {}
    for k, b in boards.items():
        lift = sum(b) / 2048
        lower = max(-1.0, lift - NormalDist().inv_cdf(0.975) * max(0.05, stdev(b)) / math.sqrt(2048))
        tests[k] = dict(lift=lift, lower=lower, passed=lift >= 0.0025 and lower > 0)
        detail[k] = {
            key: dict(blend_only=c[1], control_only=c[-1], ties=c[0], contribution=(c[1] - c[-1]) / 8192)
            for key, c in parts[k].items()
        }
    expected = dict(
        tests=tests,
        advance=all(t["passed"] for t in tests.values()),
        truncated=0,
        seats=8192,
        visited=visited,
        eligible=eligible,
        forks=forks,
        continuations=continuations,
    )
    if result != expected:
        raise ValueError("gate drift")
    return dict(start=start_pin, done=done_pin, result=expected, descriptive=detail)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), *sys.argv[2:]), allow_nan=False))
