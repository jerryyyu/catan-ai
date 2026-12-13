"""Fresh TRAIN forks to diagnose stop preference on the native Hybrid158 menu."""

from concurrent.futures import ProcessPoolExecutor
import io
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_pair_reference as ref

c, fit = ref.c, ref.fit
SPEC = Path(__file__).resolve().parents[1] / "experiments/joint-172-stop-panel.json"
CFG = json.loads(SPEC.read_bytes())
FIRST, COUNT = CFG["seeds"]
PINS = {
    "runs/u500.npz": "2fa818736f1d090885598becaba1d6a123f37f5eb6695babd7c6e0f9c2c20e71",
    "runs/u500.meta.json": "acd3b64e1ac87b767a4d61eb74b304dcd82fc8bfd05c5d594660e7ce99b6b481",
    "runs/outcome.pt": CFG["outcome"],
}


def category(plan):
    types = [a["type"] for a in plan]
    if types == ["build_road"]:
        return "road"
    if types[:1] == ["bank_trade"] and any(t in ("build_road", "build_settlement", "build_city") for t in types[1:]):
        return "trade_build"
    return None


def collect(seed):
    c.base.select_parameter_checkpoint()
    if c.base.BACKEND != "cython" or torch.get_num_threads() != 1:
        raise ValueError("runtime")
    game = c.base.Game.new(list("abcd"), seed)
    with c.base.use_tiles_dtype("float32"):
        bots = [ref.Probe(seed * 17 + i + 1, use_polish=False) for i in range(4)]
    if any(c.base.float32_identity(b) != c.base.PRECISION or b.load_error for b in bots):
        raise ValueError("picker identity")
    seen, rows, pairs = set(), [], []
    for step in range(10000):
        seat = game.current
        bot = bots[seat]
        view = c.base.Observation.for_policy(game, seat, bot)
        if seat not in seen and game.turn >= CFG["first_turn"] and game.phase == "actions":
            probe = c.base.fork_bots([bot])[0]
            probe.contrast = "stop"
            probe.choose(view, seat)
            if probe.pair and (kind := category(probe.pair[0])):
                plan, stop = probe.pair
                if stop:
                    raise ValueError("missing stop")
                x, y = c.targets.capture(game, bots, plan, stop)
                pairs.append((seed, kind, x.graph, x.history, x.weights, x.wins, y))
                rows.append(
                    dict(
                        seed=seed,
                        seat=seat,
                        turn=game.turn,
                        step=step,
                        kind=kind,
                        plan=plan,
                        t12s=probe.probabilities,
                        labels=y.tolist(),
                    )
                )
                seen.add(seat)
        game.apply(seat, bot.choose(view, seat))
        if game.winner is not None:
            # Avoid sharing torch storage handles across spawned processes.
            return dict(seed=seed, winner=game.winner, turns=game.turn, rows=rows), [
                tuple(t.numpy() for t in pair[2:]) for pair in pairs
            ]
    raise ValueError("truncated")


def summary(rows):
    n = len(rows)
    boards = len({r["seed"] for r in rows})
    result = dict(pairs=n, boards=boards)
    if not n:
        return result
    ids = np.array([r["seed"] - FIRST for r in rows])
    labels = np.array([r["labels"] for r in rows])
    if not np.isin(labels, [0, 1]).all() or ids.min() < 0 or ids.max() >= COUNT:
        raise ValueError("labels or seed")
    picks = []
    for key in ("t12s", "outcome"):
        p = np.array([r[key] for r in rows])
        if p.shape != (n, 2) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
            raise ValueError("scores")
        picks.append(p.argmax(1))
        result[key] = dict(stops=int(picks[-1].sum()), ties=int((p[:, 0] == p[:, 1]).sum()))
    delta = picks[1] - picks[0]
    result["disagreements"] = int(np.count_nonzero(delta))
    if boards < CFG["minimum_boards"] or n < CFG["minimum_pairs"]:
        return result
    draws = np.random.default_rng(CFG["bootstrap_seed"]).integers(COUNT, size=(CFG["draws"], COUNT))

    def boot(v):
        return np.bincount(ids, weights=v, minlength=COUNT)[draws].sum(1)

    den = boot(np.ones(n))
    if den.min() == 0:
        raise ValueError("empty replicate")
    for key, v in [("stop_delta", delta), ("win_delta", delta * (labels[:, 1] - labels[:, 0]))]:
        result[key] = dict(mean=float(v.mean()), ci95=np.quantile(boot(v) / den, [0.025, 0.975]).tolist())
    return result


def manifest(workers):
    m = c.manifest(workers)
    if CFG != json.loads(SPEC.read_bytes()) or (FIRST, COUNT) != (15930000, 512) or CFG["role"] != "train":
        raise ValueError("design")
    if any(c.sha256(k) != v for k, v in PINS.items()) or torch.get_num_threads() != 1:
        raise ValueError("model or threads")
    return dict(m, design=CFG, declaration=c.sha256(SPEC), pins=PINS, precision=c.base.PRECISION)


def student():
    model = fit.full.field.load("runs/u500", fit.full.SPEC).requires_grad_(False).eval()
    state = torch.load(
        io.BytesIO(fit.checked(Path("runs/outcome.pt"), CFG["outcome"])), weights_only=True, map_location="cpu"
    )["state_dict"]
    if {k for k, v in model.state_dict().items() if not torch.equal(v, state[k])} != {"value.weight", "value.bias"}:
        raise ValueError("encoder mismatch")
    model.load_state_dict(state)
    return model


def score_batch(model, games):
    pairs = []
    rows = []
    for game, arrays in games:
        for row, tensors in zip(game["rows"], arrays, strict=True):
            pairs.append((game["seed"], row["kind"], *map(torch.from_numpy, tensors)))
            rows.append(row)
    if pairs:
        x, w, v, _ = fit.batch(fit.cache(model, pairs))
        scores = (w @ model.value(x).softmax(-1)[:, 0] + v).view(-1, 2).tolist()
        for row, score in zip(rows, scores, strict=True):
            row["outcome"] = score
    return rows


def run(folder, workers):
    start = time.monotonic()
    m = manifest(workers)
    model = student()
    folder.mkdir()
    c.base.write(folder / "start.json", m)
    files = {"start.json": c.sha256(folder / "start.json")}
    rows = []
    seeds = range(FIRST, FIRST + COUNT)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for first in seeds[::32]:
            block = range(first, min(first + 32, FIRST + COUNT))
            games = list(pool.map(collect, block))
            rows.extend(score_batch(model, games))
            for seed, (game, _) in zip(block, games, strict=True):
                if game["seed"] != seed or game["winner"] not in range(4):
                    raise ValueError("trunk")
                path = folder / f"{seed}.json"
                c.base.write(path, game)
                files[path.name] = c.sha256(path)
    if m != manifest(workers) or any(c.sha256(folder / k) != v for k, v in files.items()):
        raise ValueError("changed artifacts")
    pooled = summary(rows)
    flag = pooled["stop_delta"]["ci95"][0] > 0.10 if "stop_delta" in pooled else None
    groups = {k: summary([r for r in rows if r["kind"] == k]) for k in ("road", "trade_build")}
    c.base.write(
        folder / "DONE.json",
        dict(
            **m,
            files=files,
            pooled=pooled,
            groups=groups,
            investigate=flag,
            truncated=0,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
