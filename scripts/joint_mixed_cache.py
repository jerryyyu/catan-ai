"""Cache frozen Full500 activations on #393, requiring control and subgroup parity."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import io
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_mixed_fit as f, joint_teacher_calibration as cal

t = f.t
PRIMARY = "c6b283000e0c3bb4d59fe8600fbc31b6202850ab455401835107b2a283165aca"


def save(path, arrays):
    def write(tmp):
        with tmp.open("xb") as stream:
            np.savez(stream, **arrays)

    f.publish(path, write)
    return t.sha256(path)


def read(path, pin):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("cache digest")
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return dict(z)


@lru_cache(maxsize=1)
def planner():
    return f.ref.planner()


def features(model, bot, steps):
    x = f.student.frozen_features(model, *f.student.inputs(steps)).numpy()
    rows, error = f.ref.score(bot, steps)
    if [row["actor"] for row in rows] != [r["actor"] for r in steps]:
        raise ValueError("T12s alignment")
    return x, np.array([r["t12s"] for r in rows]), error


def build(job):
    full, folder, labels, replay, primary, out, i = job
    key = f"shard-{i:02d}"
    args = (folder, labels, cal.CAPTURE, cal.LABELS, f.CONTROL, replay)
    counts, (x, y, soft) = f.encode((full, args, i))
    model = f.parent(full)
    bot = planner()
    if bot.admission_identity() != primary["identity"]:
        raise ValueError("T12s identity")
    files = f.pilot.manifest(folder / key, i, t.pinned(folder / "DONE.json", cal.CAPTURE)["shards"][key])
    pin = t.pinned(labels / "DONE.json", cal.LABELS)["shards"][key]
    side = t.pinned(labels / key / "shard.json", pin)["files"]
    train, dev, game_ids = [], [], []
    worst = 0.0
    for name, job in f.pilot.expected(i).items():
        meta = files[name]
        n = meta["ends"]
        s, r = job["seed"], job["rotation"]
        if job["role"] == "train":
            if counts[len(train)] != [s, r, n]:
                raise ValueError("training order")
            train.append(cal.game(t.pinned(labels / key / name, side[name]), job))
            continue
        record = t.pinned(folder / key / name, meta["sha256"])
        steps = t.command(record, s, r, meta["pattern"])["ends"]
        actors = np.asarray([a for _, a in record["ends"]])
        if len(steps) != n or actors.tolist() != [a["actor"] for a in steps]:
            raise ValueError("DEV alignment")
        z, v, error = features(model, bot, steps)
        worst = max(worst, error)
        dev.append((z, v, (record["game"]["winner_position"] - actors) % 4, actors))
        game_ids.append([s, r, n])
    q, h, w = (np.concatenate(a) for a in zip(*train, strict=True))
    np.testing.assert_array_equal(y, np.eye(4, dtype=np.float32)[w])
    np.testing.assert_array_equal(soft, 0.75 * y + 0.25 * q.astype(np.float32))
    z, v, w, a = (np.concatenate(col) for col in zip(*dev, strict=True))
    train_pin = save(out / (key + "-train.npz"), dict(x=x, y=y, soft=soft, q=q, hybrid=h, games=counts))
    dev_pin = save(out / (key + "-dev.npz"), dict(x=z, t12s=v, winner=w, actor=a, games=game_ids))
    return key, dict(train=train_pin, dev=dev_pin), worst


def blocks(folder, pins, role):
    if role not in ("train", "dev"):
        raise ValueError("split")
    for i in range(32):
        key = f"shard-{i:02d}"
        data = read(folder / f"{key}-{role}.npz", pins[key][role])
        jobs = [j for j in f.pilot.expected(i).values() if j["role"] == role]
        games = data.pop("games")
        if not np.array_equal(games[:, :2], [[j["seed"], j["rotation"]] for j in jobs]) or np.any(games[:, 2] <= 0):
            raise ValueError("wrong split or order")
        if any(len(a) != games[:, 2].sum() or not np.isfinite(a).all() for a in data.values()):
            raise ValueError("cache alignment")
        yield jobs, games, data


@torch.inference_mode()
def evaluate(folder, pins, heads):
    groups = defaultdict(dict)
    for jobs, games, data in blocks(folder, pins, "dev"):
        cursor = 0
        for job, (_, r, n) in zip(jobs, games, strict=True):
            ix = slice(cursor, cursor + n)
            cursor += n
            p, s = job["pattern"], job["seed"]
            drivers = np.array([p[(a - r) % 4] for a in data["actor"][ix]])
            y = data["winner"][ix]
            x = torch.from_numpy(data["x"][ix])
            predictions = [heads[k](x).softmax(-1).numpy().astype(float) for k in f.panel.ARMS[:3]]
            probs = np.column_stack([v[:, 0] for v in predictions] + [data["t12s"][ix]])
            nll = -np.log(np.column_stack([v[np.arange(n), y] for v in predictions]).clip(1e-12))
            for name, mask in [
                ("all", slice(None)),
                ("lineup_" + p, slice(None)),
                ("driver_H", drivers == "H"),
                ("driver_G", drivers == "G"),
            ]:
                if len(y[mask]):
                    group = groups[name]
                    group[p, s] = group.get((p, s), 0) + f.panel.totals(probs[mask], nll[mask], y[mask] == 0)
    return {k: f.panel.summary(v) for k, v in groups.items()}


def parity(actual, expected):
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError("panel keys")
        for key, v in expected.items():
            parity(actual[key], v)
    else:
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0)


def verify_training(folder, pins, games, heads):
    chunks = []
    seen = []
    for _, rows, data in blocks(folder, pins, "train"):
        seen.extend(rows.tolist())
        chunks.append(tuple(data[k] for k in ("x", "y", "soft")))
    if seen != games:
        raise ValueError("training stream")
    arrays = [torch.from_numpy(np.concatenate(a)) for a in zip(*chunks, strict=True)]
    replicas = f.train(heads["parent"], *arrays)
    for k, replica in zip(("outcome", "distilled"), replicas, strict=True):
        for name, v in replica.state_dict().items():
            torch.testing.assert_close(v, heads[k].state_dict()[name], rtol=0, atol=0)


def run(full, folder, labels, replay, original, out, workers):
    start = time.monotonic()
    rev = t.source_revision()
    f.runtime()
    if rev["dirty"] or not rev["head"] or workers not in range(1, 7):
        raise ValueError("source or budget")
    primary = t.pinned(original / "DONE.json", PRIMARY)
    model = f.parent(full)
    heads = dict(parent=model.value)
    for k, pin in primary["checkpoints"].items():
        clone = deepcopy(model)
        clone.load_state_dict(f.load(original / (k + ".pt"), pin)["state_dict"])
        heads[k] = clone.value
    out.mkdir(mode=0o700)
    jobs = [(full, folder, labels, replay, primary, out, i) for i in range(32)]
    pins = {}
    worst = 0.0
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for key, digests, error in pool.map(build, jobs):
            pins[key] = digests
            worst = max(worst, error)
            print(key, time.monotonic() - start, flush=True)
    extracted = time.monotonic()
    verify_training(out, pins, primary["training"], heads)
    if worst > f.ref.TOL:
        raise ValueError("training stream or T12s drift")
    before = time.monotonic()
    results = evaluate(out, pins, heads)
    parity(results, primary["report"]["panels"])
    if t.source_revision() != rev or t.sha256(f.checkpoint(full)) != f.FULL_MODEL or t.sha256(replay) != t.REPLAY:
        raise ValueError("source or inputs changed")
    t.write(
        out / "DONE.json",
        dict(
            source=rev,
            primary=PRIMARY,
            labels=cal.LABELS,
            capture=cal.CAPTURE,
            full=f.FULL_MODEL,
            shards=pins,
            backend=t.BACKEND,
            precision=primary["precision"],
            workers=workers,
            threads=1,
            max_t12s_error=worst,
            extraction_seconds=extracted - start,
            dev_seconds=time.monotonic() - before,
            seconds=time.monotonic() - start,
            parity_atol=1e-10,
            train_head_atol=0,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:-1]), int(sys.argv[-1]))
