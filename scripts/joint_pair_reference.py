"""Descriptive T12s comparison on the 128 internal validation boards of the paired pilot."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import io
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_pair_fit as fit, joint_pair_collect as c
from scripts.joint_nine_plans import sigmoid

FIT = "23c813b58ffa102fa03f9eb1dc682c15fd2a06b9"
FIRST = fit.FIRST + 384


class Probe(c.Probe):
    probabilities = None

    def _score_sequences(self, view, seat, seqs, base_world=None):
        pending = self.pair is None
        rows = super()._score_sequences(view, seat, seqs, base_world)
        if pending and self.pair is not None:
            self.probabilities = [sigmoid(next(z for plan, z, _ in rows if plan == pick)) for pick in self.pair]
        return rows


def replay(seed, row, data):
    """Rebuild all picker probes without consulting labels or forcing alternative continuations."""
    c.base.select_parameter_checkpoint()
    if c.base.BACKEND != "cython" or torch.get_num_threads() != 1:
        raise ValueError("require single-thread Cython")
    game = c.base.Game.new(list("abcd"), seed)
    with c.base.use_tiles_dtype("float32"):
        bots = [Probe(seed * 17 + i + 1, use_polish=False) for i in range(4)]
    if any(c.base.float32_identity(bot) != c.base.PRECISION or bot.load_error for bot in bots):
        raise ValueError("wrong picker identity")
    seen = set()
    scores = []
    for step in range(10000):
        seat = game.current
        bot = bots[seat]
        view = c.base.Observation.for_policy(game, seat, bot)
        if seat not in seen and game.turn >= c.CFG["first_turn"] and game.phase == "actions":
            probe = c.base.fork_bots([bot])[0]
            probe.contrast = c.CFG["rotation"][(seed + seat) % 4]
            probe.choose(view, seat)
            if probe.pair is not None:
                r = row["records"][len(scores)]
                if (r["seat"], r["step"], r["turn"], r["kind"], r["plans"]) != (
                    seat,
                    step,
                    game.turn,
                    probe.contrast,
                    json.loads(json.dumps(probe.pair)),
                ):
                    raise ValueError("changed picker menu")
                x = c.targets.inputs(view, bot, *probe.pair)
                if any(
                    not torch.equal(getattr(x, key), data[seat][key]) for key in ("graph", "history", "weights", "wins")
                ):
                    raise ValueError("changed projection")
                seen.add(seat)
                scores.append(probe.probabilities)
        game.apply(seat, bot.choose(view, seat))
        if game.winner is not None:
            if (
                seen != set(data)
                or len(scores) != len(row["records"])
                or (game.winner, game.turn) != (row["winner"], row["turns"])
            ):
                raise ValueError("changed trunk")
            return scores
    raise ValueError("truncated replay")


def worker(seed, folder, files):
    if not FIRST <= seed < FIRST + 128:
        raise ValueError("outside validation")
    name = f"{seed}.json"
    row = json.loads(fit.checked(folder / name, files[name]))
    name = f"{seed}.pt"
    data = torch.load(io.BytesIO(fit.checked(folder / name, files[name])), map_location="cpu", weights_only=True)
    return replay(seed, row, data)


def compare(ids, labels, scores):
    ids = np.asarray(ids) - FIRST
    if (
        len(ids) == 0
        or ids.min() < 0
        or ids.max() >= 128
        or labels.shape != (len(ids), 2)
        or not np.isin(labels, [0, 1]).all()
    ):
        raise ValueError("invalid validation labels")
    draws = np.random.default_rng(fit.SEED).integers(128, size=(4000, 128))
    denom = np.bincount(ids, minlength=128)[draws].sum(1)
    if not denom.all():
        raise ValueError("empty resample")

    def metrics(p):
        if p.shape != labels.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("invalid probabilities")
        error = p - labels
        return dict(
            brier=(error**2).mean(1),
            difference_mse=np.diff(error, axis=1).ravel() ** 2,
            choice_win=labels[np.arange(len(p)), p.argmax(1)],
        )

    control = metrics(scores["t12s"])
    result = {}
    for name, p in scores.items():
        result[name] = {}
        for key, v in metrics(p).items():
            gain = (v - control[key]) * (1 if key == "choice_win" else -1)
            delta = np.bincount(ids, weights=gain, minlength=128)[draws].sum(1) / denom
            result[name][key] = dict(
                mean=float(v.mean()), gain=float(gain.mean()), interval=np.quantile(delta, [0.025, 0.975]).tolist()
            )
    return result


@torch.no_grad()
def evaluate(pairs, probs, heads):
    values = {k: [] for k in heads}
    for i in range(0, len(pairs), 32):
        x, w, v, _ = fit.batch(pairs[i : i + 32])
        for name, head in heads.items():
            values[name].extend((w @ head(x).softmax(-1)[:, 0] + v).view(-1, 2).tolist())
    scores = {k: np.array(v) for k, v in values.items()}
    scores["t12s"] = np.array(probs)
    labels = torch.stack([p[-1] for p in pairs]).numpy()
    return compare([p[0] for p in pairs], labels, scores)


def verify_runtime(folder, done, manifest):
    """Require identical checkpoint contents except for verified local build hashes."""

    def normalized(path, record):
        checkpoint = json.loads(fit.checked(path, record["parameters"]))
        for key in ("engine_binary", "scoring_binary"):
            if checkpoint["source"].pop(key) != record["binaries"][key]:
                raise ValueError("checkpoint binary mismatch")
        return checkpoint

    previous = normalized(folder.parent.parent / "checkpoints/planner_parameter.cython.json", done)
    current = normalized(c.base.CYTHON_PARAMETER_CHECKPOINT, manifest)
    if previous != current or any(done[k] != json.loads(json.dumps(manifest[k])) for k in ("release", "flags")):
        raise ValueError("runtime identity changed")

    def sources(record):
        return {
            k: v for k, v in record["binaries"].items() if k not in ("engine_binary", "scoring_binary", "tiles_binary")
        }

    if sources(done) != sources(manifest):
        raise ValueError("engine source changed")


def run(folder, pin, trained, digest, out, workers):
    started = time.monotonic()
    manifest = c.manifest(workers)
    meta = json.loads(fit.checked(trained / "DONE.json", digest))
    done = json.loads(fit.checked(folder / "DONE.json", pin))
    if (
        meta["source"] != dict(head=FIT, dirty=False)
        or meta["corpus"] != pin
        or meta["config"] != fit.CONFIG
        or meta["parent"] != c.sha256("runs/u500.npz")
    ):
        raise ValueError("source or runtime drift")
    verify_runtime(folder, done, manifest)
    out.mkdir()
    pairs = [p for p in fit.read(folder, pin) if p[0] >= FIRST]
    parent = fit.full.field.load("runs/u500", fit.full.SPEC).requires_grad_(False)
    states = torch.load(
        io.BytesIO(fit.checked(trained / "heads.pt", meta["heads"])), map_location="cpu", weights_only=True
    )
    heads = {"parent": parent.value}
    for k in ("ordinary", "paired"):
        heads[k] = deepcopy(parent.value)
        heads[k].load_state_dict(states[k], strict=True)
    cached = fit.cache(parent, pairs)
    if fit.evaluate(heads, cached) != meta["result"]:
        raise ValueError("cannot reproduce #381")
    probabilities = []
    files = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        seeds = range(FIRST, FIRST + 128)
        jobs = pool.map(partial(worker, folder=folder, files=done["files"]), seeds)
        for seed, values in zip(seeds, jobs, strict=True):
            path = out / f"{seed}.json"
            c.base.write(path, dict(seed=seed, probabilities=values))
            files[path.name] = c.sha256(path)
            probabilities.extend(values)
    if manifest != c.manifest(workers) or any(c.sha256(out / k) != v for k, v in files.items()):
        raise ValueError("changed runtime or output")
    result = evaluate(cached, probabilities, heads)
    c.base.write(
        out / "DONE.json",
        dict(
            runtime=manifest,
            validation_seeds=[FIRST, 128],
            truncated=0,
            corpus=pin,
            fit=digest,
            files=files,
            pairs=len(pairs),
            result=result,
            seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), int(sys.argv[6]))
