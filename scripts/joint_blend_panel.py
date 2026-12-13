"""Fixed mean of actor probabilities on the preregistered #172 Greedy DEV panel."""

from concurrent.futures import ProcessPoolExecutor
from functools import cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from catan_ai.bots import make_policy
from catan_ai.tiles_value import use_tiles_dtype
from scripts import joint_value_panel as panel
from scripts.joint_endturn import baseline
from scripts.joint_inputs import BoardEncoder
from scripts.joint_openhex import OwnedExtractor, continuation_games, typed_fold
from scripts.joint_query import selected_tokens
from scripts.joint_routing import PRODUCTION

POLISH = "37f76b5b3ff06f06dd016a83a1bed2eab2af13656cdff8d2efa41a3acf420913"
SPLIT = "2efeaa7e29b00f2556418bfbe80849332c5da6635ec2e5470a8070e0227b5018"
SEED = 172355
ARMS = ("t12s", "polish", "mean")
THREADS = ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def split(roles):
    names = {f"greedy-{i}" for i in range(91, 132)}
    entries = sorted((n, s) for n, s in roles["dev"] if n in names)
    if len({s for _, s in entries}) != 4139 or hashlib.sha256(json.dumps(entries).encode()).hexdigest() != SPLIT:
        raise ValueError("changed DEV sample")
    if set(entries).intersection(map(tuple, roles["train"])):
        raise ValueError("training overlap")
    return entries


def summarize(games, nine=False):
    blocks = []
    for game in games.values():
        rows = [r for r in game if not nine or r["total"] == 9]
        if rows:
            p = np.array([[r[k] for k in ARMS] for r in rows])
            if not ((p >= 0) & (p <= 1)).all():
                raise ValueError("invalid probability")
            y = np.array([r["winner"] == 0 for r in rows])
            blocks.append([len(rows), *np.square(p - y[:, None]).sum(0)])
    if not blocks:
        return None
    a = np.array(blocks)
    losses = a[:, 1:].sum(0) / a[:, 0].sum()
    result = dict(games=len(a), rows=int(a[:, 0].sum()), brier=dict(zip(ARMS, losses, strict=True)))
    if not nine:
        rng = np.random.default_rng(SEED)
        samples = np.concatenate([a[rng.integers(len(a), size=(32, len(a)))].sum(1) for _ in range(125)])
        lower = np.quantile((samples[:, 1:3] - samples[:, 3:]) / samples[:, :1], 0.025, axis=0)
        gain = losses[:2] - losses[2]
        result.update(gain=gain.tolist(), lower=lower.tolist(), advance=bool(((gain >= 0.0005) & (lower > 0)).all()))
    return result


@torch.inference_mode()
def score(model, data, rows, check):
    rows = panel.checked_rows(data, rows)
    idx = [r["index"] for r in rows]
    graph = torch.from_numpy(data["graph"][idx])
    hist = torch.as_tensor(data["history"][idx], dtype=torch.long)
    g = panel.GLOBAL
    if graph[:, g - 3 : g, 8:18].any():
        raise ValueError("private opponent features")
    scores = []
    for x, h in zip(graph.split(128), hist.split(128), strict=True):
        tokens = selected_tokens(model, x, h, torch.full((len(x), 1), g, dtype=torch.long))
        scores.extend(model.value(tokens[:, g]).softmax(1)[:, 0].tolist())
    if check:
        np.testing.assert_allclose(scores, [r["joint"] for r in panel.predict(model, data, rows)], atol=2e-5, rtol=0)
    for row, p, vp in zip(rows, scores, (graph[:, g - 4, 17] * 5).round().int().tolist(), strict=True):
        row.update(polish=p, mean=(row["t12s"] + p) / 2, total=row["points"] + vp)
    return rows


@cache
def networks(fit):
    torch.set_num_threads(1)
    with use_tiles_dtype("float32"):
        bot = make_policy(PRODUCTION, SEED)
    for net in (bot.net, bot.setup_net):
        if net.dtype_name != "float32" or net._native_engine is None:
            raise ValueError("requires Accelerate float32 on both networks")
    return bot, panel.load("polish", fit, POLISH)[0]


def shard(args):
    root, raw, fit, name, seeds, seal, source = args
    i = int(name.split("-")[1])
    if panel.sha256(raw / f"shard-{i:05d}.receipt.json") != source:
        raise ValueError("wrong source")
    folder = root / "input" / name
    digest = panel.read(folder / "DONE.json", seal)["archive_sha256"]
    path = folder / "games.zip"
    if panel.sha256(path) != digest:
        raise ValueError("wrong archive")
    bot, model = networks(fit)
    games = {}
    with ZipFile(path) as archive:
        for replay in continuation_games(raw, i):
            seed = replay["seed"]
            if seed not in seeds:
                continue
            if seed in games:
                raise ValueError("duplicate replay")
            data = panel.unpack(archive.read(str(seed)))
            rows = baseline(bot, replay, data, extractor=OwnedExtractor(replay, BoardEncoder()), driver=typed_fold())
            if not games and rows != baseline(bot, replay, data):
                raise ValueError("replay parity")
            games[seed] = score(model, data, rows, not games)
    if set(games) != seeds or panel.sha256(path) != digest:
        raise ValueError("incomplete or changed archive")
    return games, bot.admission_identity()


def run(root, raw, fit, out, workers):
    start = time.monotonic()
    panel.refuse_existing(out)
    revision = panel.source_revision()
    if (
        revision["dirty"]
        or panel.BACKEND != "cython"
        or os.getenv("CATAN_TILES_ACCEL") != "1"
        or any(os.getenv(k) != "1" for k in THREADS)
    ):
        raise ValueError("clean single-thread Cython Accelerate producer required")
    m = panel.read(root / "fit/DONE.json", panel.PARENT)
    entries = split(m["roles"])
    jobs = [
        (root, raw, fit, n, {s for name, s in entries if name == n}, m["inputs"][n], m["config"]["source_sha256"][n])
        for n in sorted({n for n, _ in entries})
    ]
    games = {}
    identity = None
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for block, actual in pool.map(shard, jobs):
            if identity is not None and actual != identity:
                raise ValueError("inconsistent comparator")
            identity = actual
            games.update(block)
            print(len(games), time.monotonic() - start, flush=True)
    if len(games) != 4139 or panel.source_revision() != revision:
        raise ValueError("incomplete or changed producer")
    result = dict(
        revision=revision,
        workers=workers,
        threads=1,
        backend=panel.BACKEND,
        tiles="float32 accelerate",
        setup="float32 accelerate",
        production=identity,
        parent=panel.PARENT,
        polish=POLISH,
        split=SPLIT,
        seed=SEED,
        draws=4000,
        arms=ARMS,
        summary=summarize(games),
        nine=summarize(games, True),
        games=games,
        elapsed=time.monotonic() - start,
    )
    panel.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(panel.sha256(out))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), int(sys.argv[5]))
