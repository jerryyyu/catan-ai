"""Measure the cost and dispersion of single-action forks on reused TRAIN boards."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from catan_ai.power import required_clusters
from scripts import joint_action_forks as forks, joint_stop_panel as s

SPEC = s.SPEC.with_name("joint-172-action-pilot.json")
CFG = json.loads(SPEC.read_bytes())
FIRST, COUNT = CFG["seeds"]
POLICIES = CFG["policies"]
base = s.c.base


def manifest(workers):
    m = s.manifest(workers)
    if (
        CFG != json.loads(SPEC.read_bytes())
        or CFG["role"] != "train"
        or FIRST != s.FIRST
        or not 2 <= COUNT <= s.COUNT
        or CFG["candidate"] != s.PINS["runs/outcome.pt"]
        or CFG["first_turn"] != 40
        or POLICIES != ["hybrid158", "full500"]
    ):
        raise ValueError("unexpected TRAIN design")
    return dict(m, design=CFG, declaration=s.c.sha256(SPEC), parent_declaration=m["declaration"])


def archive(folder):
    seal = json.loads(s.fit.checked(folder / "DONE.json", CFG["reference"]))
    if (
        seal["truncated"]
        or seal["design"] != s.CFG
        or seal["pins"] != s.PINS
        or seal["declaration"] != s.c.sha256(s.SPEC)
    ):
        raise ValueError("reference mismatch")
    result = {}
    for seed in range(FIRST, FIRST + COUNT):
        name = f"{seed}.json"
        game = json.loads(s.fit.checked(folder / name, seal["files"][name]))
        if game["seed"] != seed:
            raise ValueError("reference seed")
        result[seed] = game["winner"], game["turns"]
    return result


@lru_cache(maxsize=1)
def candidate():
    # #405 loads its student in place. #425 separately verifies and loads the policy.
    return s.student()


def collect(key):
    policy, seed = key
    start = time.monotonic()
    base.select_parameter_checkpoint()
    if base.BACKEND != "cython" or torch.get_num_threads() != 1:
        raise ValueError("single-thread Cython required")
    model = candidate()
    game = base.Game.new(list("abcd"), seed)
    with base.use_tiles_dtype("float32"):
        bots = forks.control_planners(seed, policy)
    digest = base.RELEASES[base.PRIMARY][1] if policy == "hybrid158" else s.PINS["runs/u500.npz"]
    if any(base.float32_identity(b) != base.PRECISION or b.load_error or b.joint_sha256 != digest for b in bots):
        raise ValueError("unexpected policy or precision")
    row = forks.board(game, bots, model, first_turn=CFG["first_turn"])
    return dict(
        row, seed=seed, policy=policy, policy_sha256=digest, precision=base.PRECISION, seconds=time.monotonic() - start
    )


def sensitivity(seconds_per_board):
    """Cost scenarios only. Never estimate required N from sparse observed variance.

    One candidate, two potentially dependent policies. Bonferroni for both
    false positives and misses so the normal approximation targets at least
    80% joint power for positive lower bounds. No point-estimate bar here.
    """
    if not np.isfinite(seconds_per_board) or seconds_per_board <= 0:
        raise ValueError("invalid board cost")
    scenarios = []
    for sigma in (.05, .10, .20):
        for lift in (.0025, .005, .01):
            boards = required_clusters(sigma, lift, alpha=.025, power=.90)
            scenarios.append(dict(
                board_sd=sigma, lift=lift, boards_per_policy=boards,
                worker_hours=boards * seconds_per_board / 3600,
            ))
    return dict(
        method="normal approximation, sensitivity only, no admission or seed allocation",
        one_sided_alpha_per_policy=.025, power_per_policy=.90, scenarios=scenarios,
    )


def summary(rows, policy):
    if len(rows) != COUNT or policy not in POLICIES:
        raise ValueError("incomplete panel")
    lifts = []
    eligible = changed = changed_boards = added_stops = removed_stops = 0
    gains = losses = cancellation_boards = 0
    for seed, row in enumerate(rows, FIRST):
        if (
            row["seed"] != seed
            or row["policy"] != policy
            or row["winner"] not in range(4)
            or len(row["decisions"]) != 4
            or not np.isfinite(row["seconds"]) or row["seconds"] <= 0
        ):
            raise ValueError("unexpected trunk")
        delta = 0
        before = changed
        previous_swings = gains + losses
        for seat, r in enumerate(row["decisions"]):
            if r is None:
                continue
            eligible += 1
            out = r["outcome"]
            if (
                seat != r["seat"]
                or not CFG["first_turn"] <= r["turn"] <= row["turns"]
                or out["winner"] not in range(4)
                or out["turns"] < r["turn"]
            ):
                raise ValueError("invalid branch")
            if not r["changed"]:
                if r["candidate"] != r["control"] or out != dict(winner=row["winner"], turns=row["turns"]):
                    raise ValueError("agreement cannot change outcome")
                continue
            changed += 1
            added_stops += r["candidate"] == "end_turn" and r["control"] != "end_turn"
            removed_stops += r["control"] == "end_turn" and r["candidate"] != "end_turn"
            swing = int(out["winner"] == seat) - int(row["winner"] == seat)
            gains += swing > 0
            losses += swing < 0
            delta += swing
        cancellation_boards += gains + losses > previous_swings and delta == 0
        changed_boards += changed > before
        if row["lift"] != delta / 4:
            raise ValueError("incorrect denominator")
        lifts.append(delta / 4)
    x = np.array(lifts)
    rng = np.random.default_rng(CFG["bootstrap_seed"])
    draws = rng.choice(x, (CFG["draws"], COUNT))
    cost = sum(r["seconds"] for r in rows)
    return dict(
        boards=COUNT,
        seat_wins_gained=gains,
        seat_wins_lost=losses,
        cancelled_boards=cancellation_boards,
        nonzero_boards=int(np.count_nonzero(x)),
        sensitivity=sensitivity(cost / COUNT),
        eligible=eligible,
        missing=4 * COUNT - eligible,
        changed=changed,
        changed_boards=changed_boards,
        inspect=changed_boards < CFG["minimum_changed_boards"],
        added_stops=added_stops,
        removed_stops=removed_stops,
        lift=float(x.mean()),
        ci95=np.quantile(draws.mean(1), [0.025, 0.975]).tolist(),
        board_sd=float(x.std(ddof=1)),
        worker_seconds=cost,
    )


def run(reference, folder, workers):
    start = time.monotonic()
    m = manifest(workers)
    expected = archive(reference)
    folder.mkdir()
    base.write(folder / "start.json", m)
    files = {"start.json": s.c.sha256(folder / "start.json")}
    rows = {p: [] for p in POLICIES}
    keys = [(p, seed) for seed in expected for p in POLICIES]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key, row in zip(keys, pool.map(collect, keys), strict=True):
            p, seed = key
            if (row["policy"], row["seed"]) != key or (
                p == "hybrid158" and (row["winner"], row["turns"]) != expected[seed]
            ):
                raise ValueError("trunk mismatch")
            path = folder / f"{p}-{seed}.json"
            base.write(path, row)
            files[path.name] = s.c.sha256(path)
            rows[p].append(row)
    if (
        m != manifest(workers)
        or expected != archive(reference)
        or any(s.c.sha256(folder / k) != v for k, v in files.items())
    ):
        raise ValueError("changed inputs or results")
    base.write(
        folder / "DONE.json",
        dict(
            **m,
            files=files,
            truncated=0,
            seconds=time.monotonic() - start,
            panels={p: summary(rows[p], p) for p in POLICIES},
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
