"""Matched own-nine DEV plan forks. Intervene once per seat, then resume Hybrid158."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
import sys
import time

from scripts import joint_nine_plans as scorer, joint_plan_panel as base, joint_tuned_critic as tuned
from scripts.joint_native_critic import NativeCritic

ARMS = ("raw", "calibrated", "blend")
GATE = "8611a1b2b485fef6cbf33be31becbfb4df0ef9baf3479d9deaede5e3fbfdce07"
DESIGN = dict(
    role="dev",
    panels=["Hybrid158"],
    start=15900000,
    seeds_per_panel=2048,
    inference="paired_normal",
    variance_floor=0.05,
    multiplicity=2,
    precision=base.PRECISION,
    critics=list(ARMS),
    gate_receipt=GATE,
    fit=tuned.FIT,
    parent=tuned.PARENT,
    beta=[list(x) for x in scorer.BETA],
    eligibility="first complete plan disagreement per seat at own nine in the picker",
    gates=dict(minimum_paired_win_lift=0.0025, minimum_paired_lcb=0.0),
    power=dict(alternative_effect=0.01, planning_sigma=0.12, power=0.90),
)
SPEC = base.SPEC.with_name("joint-172-nine-panel.json")


def declaration():
    if json.loads(SPEC.read_bytes()) != dict(DESIGN, seeds=[DESIGN["start"], DESIGN["seeds_per_panel"]]):
        raise ValueError("wrong declaration")
    proof = Path("runs/nine372.json")
    if base.sha256(proof) != GATE:
        raise ValueError("wrong calibration receipt")
    r = json.loads(proof.read_bytes())
    if not r["result"]["primary"]["advance"] or any(r[k] != DESIGN[k] for k in ("beta", "fit", "parent")):
        raise ValueError("failed prerequisite")
    return base.sha256(SPEC)


@lru_cache(maxsize=1)
def critic():
    return tuned.load(Path("runs/tuned"))


def choose(rows):
    if not any(not seq for seq, _ in rows) or any(
        len(values) != 4 or any(not 0 <= p <= 1 for p in values) for _, values in rows
    ):
        raise ValueError("invalid scores")
    plans = [seq for seq, _ in rows]
    picks = [max(range(len(rows)), key=lambda i: rows[i][1][k]) for k in (0, 2, 3)]
    return {name: plans[i] for name, i in zip(ARMS, picks, strict=True)}


class Probe(NativeCritic):
    observing = False
    fork = None
    menus = 0

    def _score_sequences(self, view, seat, seqs, base_world=None):
        rows = super()._score_sequences(view, seat, seqs, base_world)
        if self.observing and self.fork is None and self.prior is not None and base_world is not None:
            scores = scorer.score(self, critic(), view, seqs)
            picks = choose(scores)
            self.menus += 1
            if any(seq != picks["raw"] for seq in picks.values()):
                self.fork = picks
        return rows


def cluster(seed):
    start = time.monotonic()
    base.select_parameter_checkpoint()
    game = base.Game.new(list("abcd"), seed)
    with base.use_tiles_dtype("float32"):
        bots = [Probe(seed * 17 + i + 1, use_polish=False) for i in range(4)]
    if any(base.float32_identity(b) != base.PRECISION or b.load_error for b in bots):
        raise ValueError("wrong continuation backend")
    forks = [None] * 4
    visits = [0] * 4
    menus = [0] * 4
    for _ in range(10000):
        seat = game.current
        bot = bots[seat]
        view = base.Observation.for_policy(game, seat, bot)
        me = view.players[seat]
        if (
            forks[seat] is None
            and view.phase == "actions"
            and me.public_points + me.development.count("victory_point") == 9
        ):
            if len(view.events) != len(game.events) or view.setup_index != 8:
                raise ValueError("incomplete native history")
            visits[seat] += 1
            probe = base.fork_bots([bot])[0]
            probe.observing = True
            probe.choose(view, seat)
            menus[seat] += probe.menus
            if probe.fork is not None:
                plans = [probe.fork[k] for k in ARMS]
                branch = base.branches(game, bots, probe.fork, ARMS)
                branch["plan_groups"] = [plans.index(p) for p in plans]
                branch["lengths"] = list(map(len, plans))
                forks[seat] = branch
        game.apply(seat, bot.choose(view, seat))
        if game.winner is not None:
            return dict(
                seed=seed,
                turns=game.turn,
                winner=game.winner,
                visits=visits,
                menus=menus,
                forks=forks,
                seconds=time.monotonic() - start,
            )
    raise ValueError("truncation")


def diffs(row):
    wins = dict.fromkeys(ARMS, 0)
    if row["winner"] not in range(4) or len(row["forks"]) != 4:
        raise ValueError("bad trunk")
    for seat, (fork, visits, menus) in enumerate(zip(row["forks"], row["visits"], row["menus"], strict=True)):
        if min(visits, menus) < 0 or (menus and not visits):
            raise ValueError("invalid counts")
        if fork is None:
            continue
        g = fork["plan_groups"]
        out = fork["outcomes"]
        if (
            not menus
            or len(g) != 3
            or not 2 <= len(set(g)) == fork["unique"] <= 3
            or fork["seat"] != seat
            or fork["turn"] > row["turns"]
            or set(out) != set(ARMS)
        ):
            raise ValueError("invalid fork")
        for i, k in enumerate(ARMS):
            o = out[k]
            if (
                g.index(g[i]) != g[i]
                or o != out[ARMS[g[i]]]
                or o["winner"] not in range(4)
                or o["turns"] < fork["turn"]
            ):
                raise ValueError("invalid continuation")
            wins[k] += int(o["winner"] == seat)
    return {k: (wins["blend"] - wins[k]) / 4 for k in ARMS[:2]}


def summary(rows):
    if [r["seed"] for r in rows] != list(range(DESIGN["start"], DESIGN["start"] + DESIGN["seeds_per_panel"])):
        raise ValueError("wrong boards")
    deltas = list(map(diffs, rows))
    tests = {}
    for k in ARMS[:2]:
        values = [d[k] for d in deltas]
        lower = base.paired_normal_lcb(values, alpha=0.025, sd_floor=DESIGN["variance_floor"])
        lift = mean(values)
        tests[k] = dict(lift=lift, lower=lower, passed=lift >= DESIGN["gates"]["minimum_paired_win_lift"] and lower > 0)
    forks = [f for r in rows for f in r["forks"] if f is not None]
    return dict(
        tests=tests,
        advance=all(t["passed"] for t in tests.values()),
        truncated=0,
        seats=4 * len(rows),
        visited=sum(bool(v) for r in rows for v in r["visits"]),
        eligible=sum(bool(v) for r in rows for v in r["menus"]),
        forks=len(forks),
        continuations=sum(f["unique"] for f in forks),
    )


def run(folder, workers):
    rev = base.source_revision()
    flags = {
        k: os.getenv(k)
        for k in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS",
            "CATAN_TILES_ACCEL",
        )
    }
    if (
        rev["dirty"]
        or not rev["head"]
        or base.BACKEND != "cython"
        or not 1 <= workers <= 8
        or set(flags.values()) != {"1"}
        or os.getenv("PYTHONHASHSEED") != "0"
        or Path(os.environ["CATAN_PARAMETER_MODEL"]).resolve() != base.CYTHON_PARAMETER_CHECKPOINT.resolve()
    ):
        raise ValueError("requires clean bound single-thread Cython")
    base.select_parameter_checkpoint()
    critic()

    def manifest():
        return dict(
            source=base.source_revision(),
            binaries=base.source_files(),
            workers=workers,
            design=DESIGN,
            flags=flags,
            backend=base.BACKEND,
            release=base.RELEASES[base.PRIMARY],
            declaration=declaration(),
            power=base.check_design(DESIGN),
            parameters=base.sha256(base.CYTHON_PARAMETER_CHECKPOINT),
            weights={
                s: base.sha256(Path(s))
                for s in (
                    "runs/tuned/critics.pt",
                    "runs/tuned/DONE.json",
                    "runs/u500.npz",
                    "runs/u500.meta.json",
                    "checkpoints/u158.npz",
                    "checkpoints/value_tiles_va_t12s.npz",
                    "checkpoints/value_tiles_va_p1.npz",
                )
            },
        )

    start = manifest()
    if start["source"] != rev:
        raise ValueError("source changed")
    folder.mkdir()
    base.write(folder / "start.json", start)
    pin = base.sha256(folder / "start.json")
    began = time.monotonic()
    files = {}
    rows = []
    seeds = range(DESIGN["start"], DESIGN["start"] + DESIGN["seeds_per_panel"])
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed, row in zip(seeds, pool.map(cluster, seeds), strict=True):
            name = f"{seed}.json"
            base.write(folder / name, row)
            files[name] = base.sha256(folder / name)
            rows.append(row)
    if (
        manifest() != start
        or base.sha256(folder / "start.json") != pin
        or any(base.sha256(folder / k) != h for k, h in files.items())
    ):
        raise ValueError("changed inputs or files")
    base.write(
        folder / "DONE.json",
        dict(**start, start=pin, files=files, result=summary(rows), seconds=time.monotonic() - began),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
