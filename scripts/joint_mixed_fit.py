"""Frozen Full500 paired TRAIN readouts and one mixed DEV panel. #172 comment 7671070400."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import io
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_mixed_inputs as student, joint_mixed_panel as panel, joint_pilot_reference as ref
from scripts.artifact_guard import publish
from scripts.joint_model import JointModel
from scripts.t13_policy_data import board_layout

pilot = panel.pilot
t = pilot.t
FULL_MODEL = "69df66b5e37d45fb1a9ba5b34d000e8256c1e7f363a5aa8277cf0ef1b9ec8ddc"
CONTROL = "5b520fd56650083bf3494a47790790ecb19f0c18c12ebb5d035e35294d921d4c"
REFERENCE = "c0ca1c9f03fe69006bf4e37c85171a7a13680402385128024e4fde65faeaa2f0"
CONFIG = dict(epochs=8, seed=172304, batch=1024, lr=0.001, weight_decay=0.01, encoder_batch=512, teacher=0.25)


def runtime():
    pilot.environment()
    torch.set_num_threads(1)
    if torch.get_num_threads() != 1 or student.targets.TEACHER_WEIGHT != CONFIG["teacher"]:
        raise ValueError("training configuration")


def checkpoint(full):
    if t.pinned(full / "DONE.json", pilot.FULL)["epochs"][0]["sha256"] != FULL_MODEL:
        raise ValueError("Full500 receipt")
    return full / "epoch-1.pt"


def load(path, pin):
    import hashlib

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("changed checkpoint")
    return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)


@lru_cache(maxsize=1)
def parent(full):
    runtime()
    saved = load(checkpoint(full), FULL_MODEL)
    model = JointModel(board_layout(), width=saved["width"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval().requires_grad_(False)


def encode(job):
    full, args, i = job
    model = parent(full)
    chunks = []
    buffer = []
    counts = []
    n = 0
    for key, (g, h), (hard, soft) in student.training_games(*args, i):
        counts.append([*key, len(g)])
        if not (len(g) == len(h) == len(hard) == len(soft) > 0):
            raise ValueError("unaligned features")
        buffer.append((g, h, hard, soft))
        n += len(g)
        if n >= CONFIG["encoder_batch"]:
            chunks.append(block(model, buffer))
            buffer = []
            n = 0
    if buffer:
        chunks.append(block(model, buffer))
    expected = [(j["seed"], j["rotation"]) for j in pilot.expected(i).values() if j["role"] == "train"]
    if [(s, r) for s, r, _ in counts] != expected:
        raise ValueError("wrong TRAIN split")
    return counts, tuple(np.concatenate(v) for v in zip(*chunks, strict=True))


def block(model, buffer):
    g, h, hard, soft = [np.concatenate(items) for items in zip(*buffer, strict=True)]
    return student.frozen_features(model, g, h).numpy(), hard, soft


def train(head, x, hard, soft):
    if (
        x.ndim != 2
        or hard.shape != soft.shape
        or hard.shape != (len(x), 4)
        or not len(x)
        or not torch.isfinite(x).all()
        or not ((hard == 0) | (hard == 1)).all()
    ):
        raise ValueError("invalid features")
    for y in (hard, soft):
        if (y < 0).any() or not torch.allclose(y.sum(1), torch.ones_like(y[:, 0]), rtol=0, atol=1e-6):
            raise ValueError("invalid target")
    if (soft + 1e-6 < hard * (1 - CONFIG["teacher"])).any():
        raise ValueError("lost outcome")
    heads = [deepcopy(head).requires_grad_(True) for _ in range(2)]
    optimizer = torch.optim.AdamW(
        [p for layer in heads for p in layer.parameters()], lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    rng = torch.Generator().manual_seed(CONFIG["seed"])
    for _ in range(CONFIG["epochs"]):
        for ids in torch.randperm(len(x), generator=rng).split(CONFIG["batch"]):
            optimizer.zero_grad(set_to_none=True)
            losses = student.paired_losses(heads, x[ids], (hard[ids], soft[ids]))
            loss = sum(losses)
            if not torch.isfinite(loss):
                raise ValueError("diverged")
            loss.backward()
            optimizer.step()
    return heads


def decision(report):
    gains = report["panels"]["all"]["distilled_gain"]
    return dict(
        advance=bool(
            gains["parent_brier"]["delta"] >= 0.0005
            and all(
                gains[k + "_brier"]["ci95"][0] > 0 and gains[k + "_nll"]["delta"] >= 0 for k in ("parent", "outcome")
            )
        ),
        beats_t12s_actor_brier=bool(gains["t12s_brier"]["ci95"][0] > 0),
    )


def run(full, folder, capture, labels, label_pin, receipt, reference, out, workers):
    start = time.monotonic()
    runtime()
    rev = t.source_revision()
    if rev["dirty"] or not rev["head"] or not 1 <= workers <= 6:
        raise ValueError("source or budget")
    bot = ref.planner()
    baseline = t.pinned(reference / "DONE.json", REFERENCE)
    if (
        baseline["identity"] != bot.admission_identity()
        or baseline["precision"] != t.PRECISION
        or baseline["max_probability_error"] > ref.TOL
    ):
        raise ValueError("T12s qualification")
    model = parent(full)
    args = (folder, labels, capture, label_pin, CONTROL, receipt)
    out.mkdir(mode=0o700)
    blocks = []
    games = []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, (counts, data) in enumerate(pool.map(encode, [(full, args, i) for i in range(32)])):
            if not i:
                # Recheck the first batch against individual-game inference in the parent.
                _, (g, h), (y, q) = next(student.training_games(*args, 0))
                np.testing.assert_allclose(
                    student.frozen_features(model, g, h).numpy(), data[0][: len(g)], rtol=1e-5, atol=1e-5
                )
                for a, b in zip((y, q), data[1:], strict=True):
                    np.testing.assert_array_equal(a, b[: len(g)])
            blocks.append(data)
            games.extend(counts)
            print("encoded", len(games), time.monotonic() - start, flush=True)
    x, y, q = [torch.from_numpy(np.concatenate(v)) for v in zip(*blocks, strict=True)]
    if len(games) != 6144 or len(x) != sum(row[2] for row in games):
        raise ValueError("missing games")
    heads = {"parent": model.value}
    pins = {}
    for name, head in zip(("outcome", "distilled"), train(model.value, x, y, q), strict=True):
        saved = load(checkpoint(full), FULL_MODEL)
        for k, v in head.state_dict().items():
            saved["state_dict"]["value." + k] = v
        path = out / f"{name}.pt"
        publish(path, lambda p, obj=saved: torch.save(obj, p))
        pins[name] = t.sha256(path)
        restored = deepcopy(model)
        restored.load_state_dict(load(path, pins[name])["state_dict"], strict=True)
        heads[name] = restored.value
    errors = []

    @torch.inference_mode()
    def predict(steps):
        features = student.frozen_features(model, *student.inputs(steps))
        scores = {k: h(features).softmax(-1).numpy() for k, h in heads.items()}
        rows, error = ref.score(bot, steps)
        errors.append(error)
        scores["t12s"] = [r["t12s"] for r in rows]
        if len(errors) % 128 == 0:
            print("evaluated", len(errors), time.monotonic() - start, flush=True)
        return scores

    report = panel.evaluate(folder, capture, CONTROL, receipt, predict)
    if (
        t.source_revision() != rev
        or t.sha256(checkpoint(full)) != FULL_MODEL
        or t.sha256(labels / "DONE.json") != label_pin
        or t.sha256(reference / "DONE.json") != REFERENCE
        or t.sha256(receipt) != t.REPLAY
        or any(t.sha256(out / f"{k}.pt") != v for k, v in pins.items())
    ):
        raise ValueError("changed inputs")
    t.write(
        out / "DONE.json",
        dict(
            source=rev,
            config=CONFIG,
            full=pilot.FULL,
            parent=FULL_MODEL,
            control=CONTROL,
            labels=label_pin,
            reference=REFERENCE,
            identity=baseline["identity"],
            precision=t.PRECISION,
            backend=t.BACKEND,
            max_t12s_error=max(errors),
            checkpoints=pins,
            training=games,
            rows=len(x),
            report=report,
            decision=decision(report),
            seconds=time.monotonic() - start,
            workers=workers,
            threads=1,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        Path(sys.argv[4]),
        sys.argv[5],
        Path(sys.argv[6]),
        Path(sys.argv[7]),
        Path(sys.argv[8]),
        int(sys.argv[9]),
    )
