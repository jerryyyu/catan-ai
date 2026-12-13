"""Recover #405 TRAIN inputs without repeating either forced continuation.

The worker is blind to the sealed outcomes and plans. The parent joins by
ordered seed and decision, then verifies both original critics. Never use
these selected boards for an independent gameplay claim.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_stop_panel as s

SEAL = "6e81cf004d9ea3052a1ff1d66f6eaf802c4239172a94f3552ae4d45fa9c45cef"
HEAD = "38732a6a052cb327086d15bd1c99d6571fe4437b"


def reference(folder):
    data = json.loads(s.fit.checked(folder / "DONE.json", SEAL))
    files = data["files"]
    if (
        data["source"] != dict(head=HEAD, dirty=False)
        or data["truncated"]
        or data["declaration"] != s.c.sha256(s.SPEC)
        or data["design"] != s.CFG
        or data["precision"] != s.c.base.PRECISION
        or data["pins"] != s.PINS
    ):
        raise ValueError("unexpected #405 reference")
    start = json.loads(s.fit.checked(folder / "start.json", files["start.json"]))
    if any(data[k] != v for k, v in start.items()):
        raise ValueError("start mismatch")
    games = {}
    for seed in range(s.FIRST, s.FIRST + s.COUNT):
        name = f"{seed}.json"
        game = json.loads(s.fit.checked(folder / name, files[name]))
        if game["seed"] != seed:
            raise ValueError("wrong seed")
        games[seed] = game
    return start, games


def replay(seed):
    c = s.c
    c.base.select_parameter_checkpoint()
    if c.base.BACKEND != "cython" or torch.get_num_threads() != 1:
        raise ValueError("require single-thread Cython")
    game = c.base.Game.new(list("abcd"), seed)
    with c.base.use_tiles_dtype("float32"):
        bots = [s.ref.Probe(seed * 17 + i + 1, use_polish=False) for i in range(4)]
    if any(c.base.float32_identity(b) != c.base.PRECISION or b.load_error for b in bots):
        raise ValueError("picker identity")
    seen, rows, pairs = set(), [], []
    for step in range(10000):
        seat = game.current
        bot = bots[seat]
        view = c.base.Observation.for_policy(game, seat, bot)
        if seat not in seen and game.turn >= s.CFG["first_turn"] and game.phase == "actions":
            probe = c.base.fork_bots([bot])[0]
            probe.contrast = "stop"
            probe.choose(view, seat)
            if probe.pair and (kind := s.category(probe.pair[0])):
                plan, stop = probe.pair
                if stop:
                    raise ValueError("missing stop")
                x = c.targets.inputs(c.base.Observation.from_game(game, seat), bot, plan, stop)
                pairs.append(tuple(a.numpy() for a in (x.graph, x.history, x.weights, x.wins)))
                rows.append(
                    dict(
                        seed=seed, seat=seat, turn=game.turn, step=step, kind=kind, plan=plan, t12s=probe.probabilities
                    )
                )
                seen.add(seat)
        game.apply(seat, bot.choose(view, seat))
        if game.winner is not None:
            result = dict(seed=seed, winner=game.winner, turns=game.turn, rows=rows)
            return json.loads(json.dumps(result, allow_nan=False)), pairs
    raise ValueError("truncated replay")


def align(expected, actual):
    game, pairs = actual
    rows = [{k: v for k, v in row.items() if k not in ("outcome", "labels")} for row in expected["rows"]]
    if game != dict(expected, rows=rows) or len(rows) != len(pairs):
        raise ValueError("trunk, menu or T12s mismatch")
    return game, [
        (*x, np.asarray(row["labels"], dtype=np.float32)) for x, row in zip(pairs, expected["rows"], strict=True)
    ]


def check_scores(expected, scored):
    if len(expected) != len(scored):
        raise ValueError("missing score")
    for saved, row in zip(expected, scored, strict=True):
        a, b = np.asarray(saved["outcome"]), np.asarray(row["outcome"])
        if a.shape != (2,) or b.shape != (2,) or not np.allclose(a, b, rtol=0, atol=1e-6) or a.argmax() != b.argmax():
            raise ValueError("outcome score or pick mismatch")


def run(folder, out, workers):
    start = time.monotonic()
    source, games = reference(folder)
    manifest = s.manifest(workers)
    for key in ("flags", "release", "precision", "declaration", "pins", "backend"):
        if json.loads(json.dumps(manifest[key])) != source[key]:
            raise ValueError("reference identity " + key)
    student = s.student()
    out.mkdir()
    s.c.base.write(out / "start.json", dict(reference=SEAL, **manifest))
    files = {"start.json": s.c.sha256(out / "start.json")}
    count = 0
    with s.ProcessPoolExecutor(workers, mp_context=s.multiprocessing.get_context("spawn")) as pool:
        for first in range(s.FIRST, s.FIRST + s.COUNT, 32):
            seeds = range(first, first + 32)
            recovered = list(pool.map(replay, seeds))
            aligned = [align(games[k], g) for k, g in zip(seeds, recovered, strict=True)]
            expected = [r for k in seeds for r in games[k]["rows"]]
            check_scores(expected, s.score_batch(student, aligned))
            count += len(expected)
            # No outcomes or future state in the tensor cache. Labels stay in the sealed panel.
            payload = {
                k: [tuple(torch.from_numpy(t) for t in pair) for pair in pairs]
                for k, (_, pairs) in zip(seeds, recovered, strict=True)
            }
            dest = out / f"{first}.pt"
            s.c.publish(dest, lambda tmp, data=payload: torch.save(data, tmp))
            files[dest.name] = s.c.sha256(dest)
    if (
        count != 1792
        or manifest != s.manifest(workers)
        or reference(folder) != (source, games)
        or any(s.c.sha256(out / k) != v for k, v in files.items())
    ):
        raise ValueError("coverage or identity changed")
    s.c.base.write(
        out / "DONE.json",
        dict(reference=SEAL, files=files, pairs=count, boards=len(games), elapsed=time.monotonic() - start, **manifest),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
