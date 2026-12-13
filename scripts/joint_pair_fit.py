"""Matched readouts on #380 TRAIN boards only. Predeclared in #172 comment 7670214918."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from catan_ai.unified_graph_features import FEATURES, GLOBAL
from catan_ai.unified_history import HISTORY, VOCAB
from scripts import joint_pair_collect as source, joint_full500 as full
from scripts.joint_query import selected_tokens
from scripts.joint_plan_targets import paired_loss

HEAD = "a8395d805585bd3370c4dd4bb80207f7d1db70db"
FIRST = 15910000
SEED = 172380
WIDTH = 128
CONFIG = dict(
    seed=SEED,
    train_boards=384,
    validation_boards=128,
    batch=32,
    width=WIDTH,
    epochs=8,
    lr=0.001,
    decay=0.01,
    clip=1.0,
    resamples=4000,
)


def checked(path, pin):
    data = path.read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError(f"changed {path.name}")
    return data


def board(seed, row, data):
    records = row["records"]
    if (
        row["seed"] != seed
        or row["precision"] != source.base.PRECISION
        or row["winner"] not in range(4)
        or len(records) != len(data)
        or set(data) != {r["seat"] for r in records}
    ):
        raise ValueError("bad board")
    for r in records:
        seat = r["seat"]
        a, b = r["plans"]
        kind = "stop" if not b else ("between" if a[0]["type"] != b[0]["type"] else "within")
        if (
            seat not in range(4)
            or not a
            or a == b
            or not 40 <= r["turn"] <= row["turns"]
            or kind != r["kind"]
            or kind != source.CFG["rotation"][(seed + seat) % 4]
        ):
            raise ValueError("misaligned plans")
        d = data[seat]
        x, h, w, v, y = (d[k] for k in ("graph", "history", "weights", "wins", "labels"))
        n = len(x)
        if (
            not 1 <= n <= 10
            or x.shape != (n, GLOBAL + 1, FEATURES)
            or h.shape != (n, HISTORY)
            or h.dtype != torch.long
            or (h < 0).any()
            or (h >= VOCAB).any()
            or x[:, GLOBAL, 11].any()
            or x[:, GLOBAL - 3 : GLOBAL, 8:18].any()
            or not torch.allclose(x[:, GLOBAL, 9], x.new_full((n,), r["turn"] / 100))
            or any(t.dtype != torch.float32 or not t.isfinite().all() for t in (x, w, v, y))
            or w.shape != (2, n)
            or v.shape != (2,)
            or y.shape != (2,)
            or y.tolist() != r["labels"]
            or (w.gt(0).sum(0) != 1).any()
        ):
            raise ValueError("invalid features or outcome alignment")
        paired_loss(torch.zeros(n, 4), w, v, y)
        yield (seed, kind, x, h, w, v, y)


def read(folder, pin):
    done = json.loads(checked(folder / "DONE.json", pin))
    files = done["files"]
    start = json.loads(checked(folder / "start.json", files["start.json"]))
    if (
        len(files) != 1025
        or any(done[k] != v for k, v in start.items())
        or start["source"] != dict(head=HEAD, dirty=False)
        or start["backend"] != "cython"
        or start["design"] != source.CFG
        or start["declaration"] != source.sha256(source.SPEC)
        or done["coverage"] is not True
        or done["truncated"] != 0
    ):
        raise ValueError("invalid producer or coverage")
    pairs = []
    for seed in range(FIRST, FIRST + 512):
        name = f"{seed}.json"
        row = json.loads(checked(folder / name, files[name]))
        name = f"{seed}.pt"
        if row["sha256"] != files[name]:
            raise ValueError("tensor pin mismatch")
        data = torch.load(io.BytesIO(checked(folder / name, files[name])), map_location="cpu", weights_only=True)
        pairs.extend(board(seed, row, data))
    counts = Counter(r[1] for r in pairs)
    if counts != done["counts"] or any(counts[k] < v for k, v in source.CFG["minimum_pairs"].items()):
        raise ValueError("coverage mismatch")
    return pairs


@torch.no_grad()
def cache(model, pairs):
    graphs = torch.cat([r[2] for r in pairs])
    history = torch.cat([r[3] for r in pairs])
    query = torch.full((WIDTH, 1), GLOBAL, dtype=torch.long)
    parts = []
    for i in range(0, len(graphs), WIDTH):
        idx = torch.arange(i, i + WIDTH).clamp_max(len(graphs) - 1)
        x, h = graphs[idx], history[idx]
        root = selected_tokens(model, x, h, query)[:, GLOBAL]
        if i == 0:
            torch.testing.assert_close(root, model.encode(x, h)[:, GLOBAL], atol=1e-5, rtol=1e-5)
        parts.append(root[: len(graphs) - i].clone())
    chunks = torch.cat(parts).split([len(r[2]) for r in pairs])
    return [(s, k, t, w, v, y) for (s, k, _, _, w, v, y), t in zip(pairs, chunks, strict=True)]


def batch(rows):
    _, _, x, w, v, y = zip(*rows, strict=True)
    return torch.cat(x), torch.block_diag(*w), torch.cat(v), torch.cat(y)


def errors(logits, w, v, y):
    e = (w @ logits.softmax(-1)[:, 0] + v - y).view(-1, 2)
    return torch.stack((e.square().mean(1), (e[:, 0] - e[:, 1]).square()), 1)


def fit(parent, train):
    heads = {k: deepcopy(parent).requires_grad_(True) for k in ("ordinary", "paired")}
    optim = {
        k: torch.optim.AdamW(h.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["decay"]) for k, h in heads.items()
    }
    gen = torch.Generator().manual_seed(SEED)
    for _ in range(CONFIG["epochs"]):
        for idx in torch.randperm(len(train), generator=gen).split(CONFIG["batch"]):
            x, w, v, y = batch([train[i] for i in idx.tolist()])
            for k, h in heads.items():
                optim[k].zero_grad(set_to_none=True)
                logits = h(x)
                loss = paired_loss(logits, w, v, y) if k == "paired" else errors(logits, w, v, y)[:, 0].mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(h.parameters(), CONFIG["clip"], error_if_nonfinite=True)
                optim[k].step()
    return heads


def report(seeds, kinds, metrics):
    ids = np.asarray(seeds) - FIRST - 384
    if len(ids) == 0 or ids.min() < 0 or ids.max() >= 128 or not all(np.isfinite(x).all() for x in metrics.values()):
        raise ValueError("invalid validation")

    def summary(mask):
        return dict(
            pairs=int(mask.sum()),
            **{k: dict(zip(("brier", "difference_mse"), x[mask].mean(0).tolist())) for k, x in metrics.items()},
        )

    overall = summary(np.ones(len(ids), bool))
    slices = {k: summary(np.asarray(kinds) == k) for k in sorted(set(kinds))}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(128, size=(CONFIG["resamples"], 128))
    counts = np.bincount(ids, minlength=128)[draws].sum(1)
    if not counts.all():
        raise ValueError("empty bootstrap replicate")
    tests = {}
    for k in ("parent", "ordinary"):
        gain = metrics[k][:, 1] - metrics["paired"][:, 1]
        delta = np.bincount(ids, weights=gain, minlength=128)[draws].sum(1) / counts
        low = float(np.quantile(delta, 0.025))
        control = overall[k]["difference_mse"]
        passed = (
            control > 0
            and gain.mean() >= 0.01 * control
            and low > 0
            and overall["paired"]["brier"] <= overall[k]["brier"]
        )
        tests[k] = dict(gain=float(gain.mean()), lower=low, passed=bool(passed))
    return dict(overall=overall, strata=slices, tests=tests, replicate=all(t["passed"] for t in tests.values()))


@torch.no_grad()
def evaluate(heads, rows):
    results = {k: [] for k in heads}
    for i in range(0, len(rows), 32):
        x, w, v, y = batch(rows[i : i + 32])
        for k, h in heads.items():
            results[k].append(errors(h(x), w, v, y))
    return report(
        [r[0] for r in rows], [r[1] for r in rows], {k: torch.cat(z).double().numpy() for k, z in results.items()}
    )


def run(folder, pin, out):
    started = time.monotonic()
    rev = source.base.source_revision()
    flags = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS")
    }
    if rev["dirty"] or not rev["head"] or source.base.BACKEND != "cython" or set(flags.values()) != {"1"}:
        raise ValueError("expected clean single-thread Cython")
    out.mkdir()
    parent = full.field.load("runs/u500", full.SPEC).requires_grad_(False)
    pairs = cache(parent, read(folder, pin))
    train = [r for r in pairs if r[0] < FIRST + 384]
    valid = [r for r in pairs if r[0] >= FIRST + 384]
    heads = fit(parent.value, train)
    result = evaluate(dict(parent=parent.value, **heads), valid)
    if rev != source.base.source_revision():
        raise ValueError("producer changed")
    path = out / "heads.pt"
    source.publish(path, lambda tmp: torch.save({k: h.state_dict() for k, h in heads.items()}, tmp))
    source.base.write(
        out / "DONE.json",
        dict(
            config=CONFIG,
            source=rev,
            flags=flags,
            backend=source.base.BACKEND,
            corpus=pin,
            parent=source.sha256("runs/u500.npz"),
            heads=source.sha256(path),
            train_pairs=len(train),
            result=result,
            seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
