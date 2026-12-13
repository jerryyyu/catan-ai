"""Matched T12s on #365's internal DEV set, scored from filtered OpenHex replays."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from catan_ai.local_checkpoint import select_parameter_checkpoint, CYTHON_PARAMETER_CHECKPOINT
from catan_ai.tiles_value import use_tiles_dtype
from scripts import joint_endturn as end, joint_nine_transfer as nine
from scripts.joint_value_panel import checked_rows
from scripts.openhex_build import verify

PIN = "a5c8148b94487b905d57a298b478aaf6a3e991d0d8343981a18983f056e66b59"
NETS = {
    "net": "ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e",
    "setup_net": "6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655",
}
ref = nine.ref


def runtime():
    select_parameter_checkpoint()
    if Path(os.environ["CATAN_PARAMETER_MODEL"]).resolve() != CYTHON_PARAMETER_CHECKPOINT.resolve():
        raise ValueError("unexpected parameter binding")
    torch.set_num_threads(1)
    with use_tiles_dtype("float32"):
        bot = end.make_policy(end.PRODUCTION, 172365)
    if bot.load_error or os.getenv("CATAN_TILES_ACCEL") != "1" or ref.BACKEND != "cython":
        raise ValueError("expected Cython and Accelerate")
    for attr, digest in NETS.items():
        net = getattr(bot, attr)
        if (
            net.meta["npz_sha256"] != digest
            or net.dtype_name != "float32"
            or net._native_engine is None
            or not net.parity_max_abs_diff < 1e-5
        ):
            raise ValueError("wrong Tiles runtime")
    return bot


def matched(data, rows):
    checked_rows(data, rows)
    idx = ref.turn_rows(data)
    keep, public = nine.eligible(data["graph"][idx])
    if not np.array_equal(public, [r["points"] for r in rows]):
        raise ValueError("public points mismatch")
    return [
        [
            r["index"],
            r["seat"],
            r["turn"],
            r["winner"],
            int(p),
            bool(data["labels"][r["index"], 0] < 0),
            bool(k),
            r["t12s"],
        ]
        for r, p, k in zip(rows, public, keep, strict=True)
    ]


def shard(job):
    name, root, raw, config, expected, out = job
    bot = runtime()
    i = int(name.split("-")[1])
    receipt = raw / f"shard-{i:05d}.receipt.json"
    digest = config["source_sha256"][name]
    if end.sha256(receipt) != digest:
        raise ValueError("changed replay receipt")
    cfg = dict(config, inputs=[name])
    for k in ("shard_revisions", "seed_sha256", "source_sha256", "seal_sha256"):
        cfg[k] = {name: config[k][name]}
    games = {}
    with ExitStack() as stack:
        archives, _, roles = ref.inventory(root, cfg, stack)
        if sorted(roles["dev"]) != [(name, s) for s in expected]:
            raise ValueError("wrong split")
        for replay in end.continuation_games(raw, i):
            seed = replay["seed"]
            if seed not in expected:
                continue
            if seed in games:
                raise ValueError("duplicate replay")
            data = ref.unpack(archives[name].read(str(seed)))
            games[seed] = matched(data, end.baseline(bot, replay, data, fast=True))
    if sorted(games) != expected or end.sha256(receipt) != digest:
        raise ValueError("incomplete shard")
    path = out / (name + ".json")
    end.publish(path, lambda p: p.write_text(json.dumps(games, allow_nan=False)))
    return name, end.sha256(path)


def compare(games, entries, prior):
    if len(games) != len(entries) or len(prior["counts"]) != len(entries):
        raise ValueError("bad coverage")
    probs = []
    for (name, seed), count in zip(entries, prior["counts"], strict=True):
        rows = [r for r in games[name, seed] if r[6]]
        if len(rows) != count:
            raise ValueError("unmatched nine-point count")
        probs.extend(rows)
    if not probs:
        raise ValueError("empty panel")
    for key, values in (
        ("public", [r[4] for r in probs]),
        ("masked", [r[5] for r in probs]),
        ("y", [r[3] == 0 for r in probs]),
    ):
        if not np.array_equal(prior[key], values):
            raise ValueError("misaligned " + key)
    p = np.array([r[7] for r in probs])
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("invalid T12s probability")
    tuned = prior["scores"][1]
    logit = np.log(p) - np.log1p(-p)
    mix = (p + np.exp(-np.logaddexp(0.0, -tuned))) / 2

    def score(candidate):
        return nine.summarize(prior["y"], prior["public"], np.stack([logit, candidate]), prior["counts"])

    primary = score(tuned)
    primary["arms"] = ["t12s", "tuned"]
    blend = score(np.log(mix) - np.log1p(-mix))
    blend.pop("advance")
    blend["arms"] = ["t12s", "mean"]
    return dict(primary=primary, descriptive=blend)


def run(root, raw, full, fit, panel, out, workers):
    start = time.monotonic()
    rev = ref.source_revision()
    base = ref.read(panel / "DONE.json", PIN)
    flags = {k: os.getenv(k) for k in base["threads"]}
    if rev["dirty"] or set(flags.values()) != {"1"} or not 1 <= workers <= 40:
        raise ValueError("runtime")
    runtime()
    build = verify()
    parameters = end.sha256(CYTHON_PARAMETER_CHECKPOINT)
    entries, cfg = nine.select(ref.read(full / "DONE.json", ref.PARENT), ref.read(fit / "DONE.json", nine.FIT))
    scores = panel / "scores.npz"
    if (
        base["inputs"] != cfg["seal_sha256"]
        or base["entries"] != list(map(list, entries))
        or end.sha256(scores) != base["scores"]
    ):
        raise ValueError("wrong reference")
    out.mkdir()
    jobs = [(n, root, raw, cfg, [s for a, s in entries if a == n], out) for n in cfg["inputs"]]
    files = {}
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, h in pool.map(shard, jobs):
            files[n + ".json"] = h
            print(n, len(files), time.monotonic() - start, flush=True)
    games = {(Path(n).stem, int(s)): v for n, h in files.items() for s, v in ref.read(out / n, h).items()}
    with np.load(scores, allow_pickle=False) as data:
        result = compare(games, entries, {k: data[k] for k in data.files})
    if (
        rev != ref.source_revision()
        or build != verify()
        or end.sha256(scores) != base["scores"]
        or end.sha256(panel / "DONE.json") != PIN
        or end.sha256(full / "DONE.json") != ref.PARENT
        or end.sha256(fit / "DONE.json") != nine.FIT
        or parameters != end.sha256(CYTHON_PARAMETER_CHECKPOINT)
        or any(end.sha256(out / n) != h for n, h in files.items())
        or any(end.sha256(root / n / "DONE.json") != h for n, h in base["inputs"].items())
        or any(
            end.sha256(raw / f"shard-{int(n.split('-')[1]):05d}.receipt.json") != h
            for n, h in cfg["source_sha256"].items()
        )
        or result["primary"]["rows"] != 9558
        or result["primary"]["games"] != 3200
    ):
        raise ValueError("drift or coverage")
    report = dict(
        source=rev,
        backend=ref.BACKEND,
        workers=workers,
        flags=flags,
        openhex=build,
        prior=PIN,
        files=files,
        result=result,
        nets=NETS,
        precision="float32 Accelerate",
        parameters=parameters,
        columns=["index", "seat", "turn", "winner_relative", "public", "masked", "own_nine", "t12s"],
        plan=nine.PLAN,
        inputs=base["inputs"],
        policy=end.PRODUCTION,
        elapsed=time.monotonic() - start,
    )
    end.publish(out / "DONE.json", lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(end.sha256(out / "DONE.json"), result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:7]), int(sys.argv[7]))
