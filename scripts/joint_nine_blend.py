"""#172 c7669376135. Fixed probability mean vs T12s, both calibrated on #369 only."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_nine_t12s as pair

nine, ref = pair.nine, pair.ref
CAL = "9fa1d255bad6e33346bbc94466621afbe95a3d6f3bc368f81178c030fa0ba379"
PANEL = "c3bca3974b5e11a316cc8e2a496253d02e70e3b1ced33cd4c33459a269b2b052"


def select(meta, receipt, calibration):
    names = [f"greedy-{i}" for i in range(80, 120)]
    entries = sorted((n, s) for n, s in meta["roles"]["dev"] if n in names)
    seeds = {s for _, s in entries}
    if (
        len(entries) != 4029
        or len(seeds) != 4029
        or hashlib.sha256(json.dumps(entries).encode()).hexdigest() != PANEL
        or any(
            seeds.intersection(s for _, s in rows)
            for rows in (calibration, meta["roles"]["train"], receipt["roles"]["train"], receipt["roles"]["dev"])
        )
    ):
        raise ValueError("wrong or overlapping DEV panel")
    pins = {
        k: {n: meta["config"][k][n] for n in names}
        for k in ("shard_revisions", "seed_sha256", "source_sha256", "seal_sha256")
    }
    return entries, dict(inputs=names, dev_modulus=20, dev_residue=19, **pins)


def platt(x, y):
    """Unregularized binary log loss. Reject degenerate or non-monotone solutions."""
    if (
        x.shape != y.shape
        or x.ndim != 1
        or y.dtype != bool
        or not np.isfinite(x).all()
        or y.all()
        or not y.any()
        or np.ptp(x) == 0
    ):
        raise ValueError("invalid calibration input")
    a = np.column_stack((np.ones(len(x)), x))
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        z = a @ beta
        p = np.exp(-np.logaddexp(0.0, -z))
        gradient = a.T @ (p - y)
        if np.max(np.abs(gradient)) < 1e-8:
            if beta[1] <= 0 or not np.isfinite(beta).all():
                raise ValueError("nonpositive slope")
            return beta
        beta -= np.linalg.solve(a.T @ ((p * (1 - p))[:, None] * a), gradient)
    raise ValueError("calibration did not converge")


def logits(games, entries, data):
    # Reuse all count, public VP, actor outcome, mask and probability checks.
    matched = pair.compare(games, entries, data)
    p = np.array([r[7] for k in entries for r in games[k] if r[6]])
    q = np.exp(-np.logaddexp(0.0, -data["scores"][1]))
    arms = np.stack([p, (p + q) / 2])
    return np.log(arms) - np.log1p(-arms), matched


def calibrate(folder, prior, entries):
    base = ref.read(prior / "DONE.json", pair.PIN)
    seal = ref.read(folder / "DONE.json", CAL)
    scores = prior / "scores.npz"
    if (
        base["entries"] != list(map(list, entries))
        or ref.sha256(scores) != base["scores"]
        or seal["prior"] != pair.PIN
        or seal["nets"] != pair.NETS
        or seal["inputs"] != base["inputs"]
    ):
        raise ValueError("wrong calibration lineage")
    games = {
        (Path(k).stem, int(seed)): r for k, h in seal["files"].items() for seed, r in ref.read(folder / k, h).items()
    }
    with np.load(scores, allow_pickle=False) as f:
        data = dict(f)
    raw, old = logits(games, entries, data)
    if old != seal["result"]:
        raise ValueError("calibration panel drift")
    return np.stack([platt(x, data["y"]) for x in raw])


def compare(raw, data, beta):
    if beta.shape != (2, 2) or not np.isfinite(beta).all() or (beta[:, 1] <= 0).any():
        raise ValueError("invalid calibration")
    result = {}
    for label, scores in (("primary", beta[:, 0, None] + beta[:, 1, None] * raw), ("descriptive", raw)):
        stats = nine.summarize(data["y"], data["public"], scores, data["counts"])
        stats["arms"] = ["t12s", "equal_probability_mean"]
        stats["predicted"] = np.exp(-np.logaddexp(0.0, -scores)).mean(1).tolist()
        stats["observed"] = float(data["y"].mean())
        if label == "descriptive":
            del stats["advance"]
        result[label] = stats
    return result


def run(root, raw, full, fit, prior, paired, out, workers):
    start = time.monotonic()
    revision = ref.source_revision()
    flags = {
        k: os.getenv(k)
        for k in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "CATAN_TILES_ACCEL",
        )
    }
    if revision["dirty"] or set(flags.values()) != {"1"} or not 1 <= workers <= 8:
        raise ValueError("runtime")
    torch.set_num_interop_threads(1)
    pair.runtime()
    build = pair.verify()
    meta = ref.read(full / "DONE.json", ref.PARENT)
    receipt = ref.read(fit / "DONE.json", nine.FIT)
    training, _ = nine.select(meta, receipt)
    entries, cfg = select(meta, receipt, training)
    beta = calibrate(paired, prior, training)
    model, digest = ref.load("full", full, ref.PARENT)
    if receipt["parent"] != ref.PARENT or receipt["checkpoint"] != digest:
        raise ValueError("wrong parent")
    model.requires_grad_(False)
    tail = nine.fit.Tail(model.global_attention)
    arms = torch.nn.ModuleDict(dict(linear=deepcopy(model.value), tuned=deepcopy(model.value), tail=deepcopy(tail)))
    weights = (fit / "critics.pt").read_bytes()
    if hashlib.sha256(weights).hexdigest() != receipt["critics"]:
        raise ValueError("wrong critic")
    arms.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True))
    arms.eval()
    params = ref.sha256(pair.CYTHON_PARAMETER_CHECKPOINT)
    pins = {
        full / "DONE.json": ref.PARENT,
        full / "epoch-1.pt": digest,
        fit / "DONE.json": nine.FIT,
        fit / "critics.pt": receipt["critics"],
        prior / "DONE.json": pair.PIN,
        paired / "DONE.json": CAL,
        pair.CYTHON_PARAMETER_CHECKPOINT: params,
    }
    out.mkdir()
    spec = dict(
        beta=beta.tolist(),
        calibration=CAL,
        prior=pair.PIN,
        fit=nine.FIT,
        parent=ref.PARENT,
        entries=entries,
        source=revision,
        flags=flags,
        workers=workers,
        nets=pair.NETS,
        parameters=params,
        plan=nine.PLAN,
        precision="float32 Accelerate",
        backend=ref.BACKEND,
        openhex=build,
        inputs=cfg["seal_sha256"],
    )
    ref.publish(out / "start.json", lambda f: f.write_text(json.dumps(spec, allow_nan=False)))
    pins[out / "start.json"] = ref.sha256(out / "start.json")
    jobs = [(n, root, raw, cfg, [s for a, s in entries if a == n], out) for n in cfg["inputs"]]
    files = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, h in pool.map(pair.shard, jobs):
            files[n + ".json"] = h
            print(n, len(files), time.monotonic() - start, flush=True)
    games = {(Path(k).stem, int(seed)): r for k, h in files.items() for seed, r in ref.read(out / k, h).items()}
    with ExitStack() as stack:
        archives, hashes, roles = ref.inventory(root, cfg, stack)
        if sorted(roles["dev"]) != entries:
            raise ValueError("wrong evaluation inventory")
        data, peak = nine.evaluate(model, tail, arms, archives, entries)
    scores, _ = logits(games, entries, data)
    result = compare(scores, data, beta)

    def save(f):
        with f.open("wb") as handle:
            np.savez(handle, raw=scores, **data)

    ref.publish(out / "scores.npz", save)
    pins[out / "scores.npz"] = ref.sha256(out / "scores.npz")
    pins.update({out / k: h for k, h in files.items()})
    pins.update({raw / f"shard-{int(n.split('-')[1]):05d}.receipt.json": h for n, h in cfg["source_sha256"].items()})
    with ExitStack() as stack:
        if (
            ref.inventory(root, cfg, stack)[1:] != (hashes, roles)
            or ref.source_revision() != revision
            or pair.verify() != build
            or any(ref.sha256(f) != h for f, h in pins.items())
            or not np.array_equal(beta, calibrate(paired, prior, training))
        ):
            raise ValueError("changed inputs")
    report = dict(
        **spec,
        files=files,
        start=pins[out / "start.json"],
        scores=pins[out / "scores.npz"],
        peak=peak,
        result=result,
        elapsed=time.monotonic() - start,
    )
    ref.publish(out / "DONE.json", lambda f: f.write_text(json.dumps(report, allow_nan=False)))
    print(ref.sha256(out / "DONE.json"), result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:8]), int(sys.argv[8]))
