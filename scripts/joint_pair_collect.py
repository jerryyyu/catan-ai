"""TRAIN-only plan alternatives. No model training, strength gate or rollout feedback into the trunk."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from functools import partial
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

import torch

from scripts import joint_plan_panel as base, joint_plan_targets as targets
from scripts.artifact_guard import publish, sha256
from scripts.joint_nine_plans import legal_shape
from scripts.joint_native_critic import NativeCritic

SPEC = Path(__file__).resolve().parents[1] / "experiments/joint-172-pair-collect.json"
CFG = json.loads(SPEC.read_bytes())


def select(rows, seat, kind):
    """Rank only with the frozen public picker. Never inspect a continuation here."""
    eligible = []
    for plan, value, world in rows:
        if value == math.inf or world.winner is not None:
            return None
        if not math.isfinite(value):
            raise ValueError("invalid planner value")
        if world.phase == "actions" and world.current == seat and {"type": "end_turn"} in world.legal_actions(seat):
            legal_shape(plan)
            eligible.append((plan, value))
    ranked = [p for p, _ in sorted(eligible, key=lambda v: -v[1])]
    active = [p for p in ranked if p]
    if not active or [] not in ranked:
        return None
    anchor = active[0]
    if kind == "stop":
        return anchor, []
    if kind not in ("between", "within"):
        raise ValueError("unknown contrast")
    for other in active[1:]:
        if other != anchor and (other[0]["type"] == anchor[0]["type"]) == (kind == "within"):
            return anchor, other
    return None


class Probe(NativeCritic):
    contrast = None
    pair = None

    def _score_sequences(self, view, seat, seqs, base_world=None):
        rows = super()._score_sequences(view, seat, seqs, base_world)
        if self.contrast and self.pair is None and self.prior is not None and base_world is not None:
            self.pair = select(rows, seat, self.contrast)
        return rows


def collect(seed, folder):
    started = time.monotonic()
    base.select_parameter_checkpoint()
    if base.BACKEND != "cython" or torch.get_num_threads() != 1:
        raise ValueError("require single-thread Cython")
    game = base.Game.new(list("abcd"), seed)
    with base.use_tiles_dtype("float32"):
        bots = [Probe(seed * 17 + i + 1, use_polish=False) for i in range(4)]
    if any(base.float32_identity(bot) != base.PRECISION or bot.load_error for bot in bots):
        raise ValueError("wrong picker identity")
    examples = {}
    records = []
    for step in range(10000):
        seat = game.current
        bot = bots[seat]
        view = base.Observation.for_policy(game, seat, bot)
        if seat not in examples and game.turn >= CFG["first_turn"] and game.phase == "actions":
            probe = base.fork_bots([bot])[0]
            probe.contrast = CFG["rotation"][(seed + seat) % 4]
            probe.choose(view, seat)
            if probe.pair is not None:
                left, right = probe.pair
                x, y = targets.capture(game, bots, left, right)
                if x.kind != probe.contrast:
                    raise ValueError("wrong pair type")
                examples[seat] = dict(graph=x.graph, history=x.history, weights=x.weights, wins=x.wins, labels=y)
                records.append(
                    dict(seat=seat, step=step, turn=game.turn, kind=x.kind, plans=[left, right], labels=y.tolist())
                )
        game.apply(seat, bot.choose(view, seat))
        if game.winner is not None:
            path = folder / f"{seed}.pt"
            publish(path, lambda tmp: torch.save(examples, tmp))
            return dict(
                seed=seed,
                winner=game.winner,
                turns=game.turn,
                records=records,
                precision=base.PRECISION,
                seconds=time.monotonic() - started,
                sha256=sha256(path),
            )
    raise ValueError("truncated trunk")


def manifest(workers):
    revision = base.source_revision()
    base.select_parameter_checkpoint()
    threads = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
    flags = {k: os.environ.get(k) for k in (*threads, "CATAN_TILES_ACCEL", "PYTHONHASHSEED")}
    if any(flags[k] != "1" for k in (*threads, "CATAN_TILES_ACCEL")) or flags["PYTHONHASHSEED"] != "0":
        raise ValueError("require single-thread math, Accelerate and fixed hash seed")
    if (
        base.BACKEND != "cython"
        or revision["dirty"]
        or not revision["head"]
        or workers < 1
        or Path(os.environ["CATAN_PARAMETER_MODEL"]).resolve() != base.CYTHON_PARAMETER_CHECKPOINT.resolve()
        or CFG["role"] != "train"
        or CFG["seeds"] != [15910000, 512]
        or CFG != json.loads(SPEC.read_bytes())
    ):
        raise ValueError("expected clean bound TRAIN producer")
    return dict(
        source=revision,
        backend=base.BACKEND,
        flags=flags,
        workers=workers,
        design=CFG,
        declaration=sha256(SPEC),
        binaries=base.source_files(),
        parameters=sha256(base.CYTHON_PARAMETER_CHECKPOINT),
        release=base.RELEASES[base.PRIMARY],
    )


def run(folder, workers):
    started = time.monotonic()
    start = manifest(workers)
    folder.mkdir()
    base.write(folder / "start.json", start)
    files = {"start.json": sha256(folder / "start.json")}
    counts = Counter()
    first, n = CFG["seeds"]
    seeds = range(first, first + n)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for seed, row in zip(seeds, pool.map(partial(collect, folder=folder), seeds), strict=True):
            if row["seed"] != seed or row["winner"] not in range(4) or row["precision"] != base.PRECISION:
                raise ValueError("unexpected board")
            counts.update(r["kind"] for r in row["records"])
            path = folder / f"{seed}.json"
            base.write(path, row)
            files[path.name] = sha256(path)
            files[f"{seed}.pt"] = row["sha256"]
    if manifest(workers) != start or any(sha256(folder / k) != v for k, v in files.items()):
        raise ValueError("changed inputs or outputs")
    coverage = all(counts[k] >= v for k, v in CFG["minimum_pairs"].items())
    base.write(
        folder / "DONE.json",
        dict(
            **start,
            files=files,
            counts=dict(counts),
            coverage=coverage,
            truncated=0,
            seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
