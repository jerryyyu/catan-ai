"""Reconstruct #339's sealed DEV handoffs and cross both projections with both tails."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_selective_value as fit
from scripts.artifact_guard import refuse_existing

ref = fit.ref
PRODUCER = "4be4b1fbc2bd16a31df72027742003aa5321d0fd"
METRICS = ("four_nll", "actor_nll", "opponent_contribution", "actor_brier")
SEED = 172356


def losses(logits, winner):
    v = np.asarray(logits, dtype=np.float64)
    w = np.asarray(winner)
    if (
        v.shape != (2, 2, len(w), 4)
        or not np.isfinite(v).all()
        or w.shape != (len(w),)
        or w.dtype.kind not in "iu"
        or not ((w >= 0) & (w < 4)).all()
    ):
        raise ValueError("invalid crossed scores")
    other = np.logaddexp.reduce(v[..., 1:], axis=-1)
    z = v[..., 0] - other
    y = w == 0
    truth = v[:, :, np.arange(len(w)), w]
    actor = np.logaddexp(0, z) - y * z
    conditional = np.where(y, 0.0, other - truth)
    nll = np.logaddexp.reduce(v, axis=-1) - truth
    np.testing.assert_allclose(nll, actor + conditional, atol=1e-10)
    return np.stack([nll, actor, conditional, (np.exp(-np.logaddexp(0, -z)) - y) ** 2], axis=-1)


def summarize(values, counts):
    counts = np.asarray(counts)
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iu"
        or len(counts) < 2
        or min(counts) < 1
        or sum(counts) != values.shape[2]
    ):
        raise ValueError("invalid boundaries")
    a, b, c, d = values.reshape(4, len(values[0, 0]), len(METRICS))
    delta = np.stack([d - a, ((c - a) + (d - b)) / 2, ((b - a) + (d - c)) / 2, d - c - b + a], axis=1)
    games = np.add.reduceat(delta, np.cumsum(counts) - counts, axis=0)
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(100):
        idx = rng.integers(len(counts), size=(100, len(counts)))
        draws.append(games[idx].sum(1) / counts[idx].sum(1)[:, None, None])
    lo, hi = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return dict(
        metrics=METRICS,
        tail_by_projection=values.mean(2).tolist(),
        contrasts=["tuned_minus_linear", "tail", "projection", "interaction"],
        effects=delta.mean(0).tolist(),
        lower=lo.tolist(),
        upper=hi.tolist(),
        draws=10000,
        seed=SEED,
    )


def check_dev(stored, dev, counts, logits):
    _, y, public, total, masked = dev
    for key, expected in dict(labels=y, public=public, total=total, masked=masked, counts=counts).items():
        np.testing.assert_array_equal(stored[key], np.asarray(expected))
    for i, key in enumerate(("linear", "tuned")):
        np.testing.assert_allclose(stored[key], ref.actor(logits[i, i]).numpy(), rtol=0, atol=2e-5, equal_nan=False)


@torch.no_grad()
def run(root, full, folder, pin, out):
    start = time.monotonic()
    refuse_existing(out)
    rev = ref.source_revision()
    if rev["dirty"] or ref.BACKEND != "cython" or not torch.backends.mps.is_available():
        raise ValueError("requires clean Cython with MPS")
    torch.set_num_threads(1)
    torch.manual_seed(fit.PLAN["seed"])
    receipt = ref.read(folder / "DONE.json", pin)
    if (
        receipt["revision"] != dict(head=PRODUCER, dirty=False)
        or receipt["backend"] != "cython"
        or receipt["parent"] != ref.PARENT
        or receipt["plan"] != fit.PLAN
    ):
        raise ValueError("unexpected fit")
    cfg = ref.subset(ref.read(full / "DONE.json", ref.PARENT))
    model, digest = ref.load("full", full, ref.PARENT)
    if digest != receipt["checkpoint"]:
        raise ValueError("changed parent")
    model.requires_grad_(False)
    tail = fit.Tail(model.global_attention)
    arms = torch.nn.ModuleDict(dict(linear=deepcopy(model.value), tuned=deepcopy(model.value), tail=deepcopy(tail)))

    def checked(name, key):
        path = folder / name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != receipt[key]:
            raise ValueError("changed artifact")
        return io.BytesIO(raw)

    arms.load_state_dict(torch.load(checked("critics.pt", "critics"), map_location="cpu", weights_only=True))
    arms.eval()
    with ExitStack() as stack:
        archives, hashes, roles = ref.inventory(root, cfg, stack)
        if (
            hashes != receipt["inputs"]
            or json.loads(json.dumps(roles)) != receipt["roles"]
            or len(roles["dev"]) != 1314
            or len(roles["train"]) != 24963
        ):
            raise ValueError("changed inventory")
        dev, counts, peak = fit.extract(model.to("mps"), tail, archives, roles["dev"])
    features = (tail(dev[0]), arms.tail(dev[0]))
    logits = torch.stack([torch.stack([arms.linear(x), arms.tuned(x)]) for x in features])
    with np.load(checked("dev.npz", "dev"), allow_pickle=False) as stored:
        check_dev(stored, dev, counts, logits)
    result = summarize(losses(logits.numpy(), dev[1].numpy()), counts)
    with ExitStack() as stack:
        if (
            ref.inventory(root, cfg, stack)[1:] != (hashes, roles)
            or ref.source_revision() != rev
            or ref.sha256(folder / "DONE.json") != pin
            or ref.sha256(full / "DONE.json") != ref.PARENT
        ):
            raise ValueError("changed inputs")
    result.update(
        producer=PRODUCER,
        fit=pin,
        revision=rev,
        backend=ref.BACKEND,
        games=len(counts),
        rows=sum(counts),
        peak=peak,
        elapsed_s=time.monotonic() - start,
    )
    ref.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(ref.sha256(out))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]))
