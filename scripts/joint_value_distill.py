"""Frozen Full500 linear value distillation, #172 preregistration 7666655068."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from scripts.joint_shadow_fit import cache, read, ref

PRODUCER = "b52e65baafb6b8080cd7eca7121123ce0762f2cb"
TEACHER = "096bbe1af8a6c55c849cf42dd51f7e7612f7425dfb0ff680cd6169eba1187213"
TRAIN = "2ce33114bccb1c62f55de94819f971d7fdb3ddb52d9848c821da813c8515839d"
DEV = "59d1d4b9a638b0b8234d2203730c3fd250abffaf6906f8ac71a860bc6a13adc9"


def split(meta, labels):
    train = [
        (f"greedy-{i}", s) for i in range(31, 37) for n, s in meta["roles"]["train"] if n == f"greedy-{i}"
    ]
    dev = [(n, s) for n, s in meta["roles"]["dev"] if n in {f"greedy-{i}" for i in range(41, 51)}]

    def digest(rows):
        return hashlib.sha256(json.dumps([s for _, s in rows]).encode()).hexdigest()

    if (
        digest(train) != TRAIN
        or digest(dev) != DEV
        or len({s for _, s in train + dev}) != 12512
        or [list(row) for row in train[:10000]] != labels["selection"]
        or list(labels["files"]) != [str(s) for _, s in train[:10000]]
    ):
        raise ValueError("unexpected split")
    return train[:10000], dev


def soft(game, idx):
    q = torch.tensor(game["values"], dtype=torch.float32)
    if (
        list(idx) != game["indices"]
        or q.shape != (len(idx), 4)
        or not q.isfinite().all()
        or (q < 0).any()
        or (q > 1).any()
        or (q.sum(1) <= 0).any()
    ):
        raise ValueError("wrong teacher handoffs")
    return q / q.sum(1, keepdim=True)


@lru_cache(maxsize=1)
def frozen(root, pin):
    torch.set_num_threads(1)
    saved = torch.load(io.BytesIO(read(root / "fit/epoch-1.pt", pin)), map_location="cpu", weights_only=True)
    model = ref.JointModel(ref.board_layout(), width=saved["width"])
    model.load_state_dict(saved["state_dict"])
    return model.eval().requires_grad_(False), saved


@lru_cache(maxsize=2)
def archive(path):
    return ZipFile(path)


@torch.no_grad()
def encode(job):
    root, pin, folder, group = job
    model, _ = frozen(root, pin)
    pieces = []
    for name, seed, digest in group:
        data = ref.unpack(archive(root / "input" / name / "games.zip").read(str(seed)))
        idx = ref.turn_rows(data)
        q = None if digest is None else soft(json.loads(read(folder / f"{seed}.json", digest)), idx)
        pieces.append((data["graph"][idx], data["history"][idx], data["labels"][idx, 1], q))
    g, h, y, qs = zip(*pieces, strict=True)
    _, x = cache.features(
        model,
        torch.from_numpy(np.concatenate(g)),
        torch.as_tensor(np.concatenate(h), dtype=torch.long),
        native=False,
        train=False,
    )
    return x.numpy(), np.concatenate(y), list(map(len, y)), None if qs[0] is None else torch.cat(qs).numpy()


def panel(pool, root, pin, folder, entries, files=None):
    jobs = [
        (
            root,
            pin,
            folder,
            [(n, s, files[str(s)] if files is not None else None) for n, s in entries[i : i + 20]],
        )
        for i in range(0, len(entries), 20)
    ]
    blocks = []
    for i, part in enumerate(pool.map(encode, jobs), 1):
        if i == 1:
            # Also verify the spawned encoder against the serial parent on identical inputs.
            serial = encode(jobs[0])
            for a, b in zip(serial, part, strict=True):
                if not np.array_equal(a, b):
                    raise ValueError("encoder parity")
        blocks.append(part)
        if i % 50 == 0:
            print("encoded", 20 * i, flush=True)
    x, y, counts, q = zip(*blocks, strict=True)
    return (
        torch.from_numpy(np.concatenate(x)),
        torch.as_tensor(np.concatenate(y), dtype=torch.long),
        np.concatenate(counts).tolist(),
        None if files is None else torch.from_numpy(np.concatenate(q)),
    )


def compare(parent, control, mixed):
    if (
        not np.isfinite([parent, control, mixed]).all()
        or min(parent[:, 0]) <= 0
        or any(not np.array_equal(parent[:, 0], a[:, 0]) for a in (control, mixed))
    ):
        raise ValueError("unmatched scores")
    result = {}
    for name, baseline in [("parent", parent), ("control", control)]:
        report = ref.compare(np.column_stack([baseline, mixed[:, 1:]]))
        report["gain"] = report["brier"][0] - report["brier"][1]
        result[name] = report
    return dict(
        panels=result,
        advance=result["parent"]["gain"] >= 0.0005 and all(r["passed"] for r in result.values()),
    )


def run(root, folder, digest, out, workers):
    start = time.monotonic()
    rev = ref.source_revision()
    flags = {
        k: os.environ.get(k)
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    }
    if rev["dirty"] or ref.BACKEND != "cython" or set(flags.values()) != {"1"} or not 1 <= workers <= 16:
        raise ValueError("producer")
    torch.manual_seed(ref.SEED)
    meta = json.loads(read(root / "fit/DONE.json", ref.PARENT))
    labels = json.loads(read(folder / "DONE.json", digest))
    if (
        labels["source"] != dict(head=PRODUCER, dirty=False)
        or labels["fit"] != ref.PARENT
        or labels["teacher"]["checkpoint_sha256"] != TEACHER
        or labels["teacher"]["variant"] != "openhex-v2"
        or labels["backend"] != "cython"
        or labels["use"] != "training-only"
    ):
        raise ValueError("invalid labels")
    train, dev = split(meta, labels)
    pin = meta["epochs"][0]["sha256"]
    model, saved = frozen(root, pin)
    pins = {}
    for name in sorted({n for n, _ in train + dev}):
        path = root / "input" / name
        pins[path / "games.zip"] = json.loads(read(path / "DONE.json", meta["inputs"][name]))[
            "archive_sha256"
        ]
    if any(ref.sha256(k) != v for k, v in pins.items()):
        raise ValueError("wrong archive")
    out.mkdir()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        x, y, counts, q = panel(pool, root, pin, folder, train, labels["files"])
        if len(y) != labels["rows"] or len(counts) != 10000:
            raise ValueError("incomplete TRAIN")
        xd, yd, sizes, _ = panel(pool, root, pin, folder, dev)
    hard = torch.nn.functional.one_hot(y, 4).float()
    heads = {"parent": model.value}
    features = {}
    checkpoints = {}
    for name, target in [("control", hard), ("mixed", (hard + q) * 0.5)]:
        block = out / f"{name}-data.pt"
        ref.publish(block, lambda p, t=target: torch.save((x, t), p))
        features[name] = ref.sha256(block)
        head = ref.train(model.value, [(block, features[name])])
        clone = deepcopy(saved)
        for k, v in head.state_dict().items():
            clone["state_dict"]["value." + k] = v
        path = out / f"{name}.pt"
        ref.publish(path, lambda p, c=clone: torch.save(c, p))
        checkpoints[name] = ref.sha256(path)
        restored = deepcopy(model)
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
        heads[name] = restored.value
    ids = np.repeat(np.arange(len(dev)), sizes)
    scores = {name: ref.measure(head, (xd, yd, ids)) for name, head in heads.items()}
    report = compare(**scores)
    if ref.source_revision() != rev or any(ref.sha256(k) != v for k, v in pins.items()):
        raise ValueError("source or inputs changed")
    report.update(
        source=rev,
        parent=ref.PARENT,
        checkpoint=pin,
        targets=digest,
        train=train,
        counts=counts,
        dev=dev,
        scores={k: v.tolist() for k, v in scores.items()},
        features=features,
        checkpoints=checkpoints,
        optimizer=ref.CONFIG,
        encoder_batch=cache.WIDTH,
        teacher_weight=0.5,
        workers=workers,
        threads=flags,
        backend=ref.BACKEND,
        torch=str(torch.__version__),
        elapsed_s=time.monotonic() - start,
    )
    ref.publish(out / "DONE.json", lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(ref.sha256(out / "DONE.json"), report["advance"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), int(sys.argv[5]))
