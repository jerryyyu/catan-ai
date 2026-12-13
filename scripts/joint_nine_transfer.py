"""#172 c7668640254. Evaluate paired selective critics at own nine VP on reused DEV only."""

from contextlib import ExitStack
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_selective_audit as audit

fit, ref = audit.fit, audit.ref
FIT = "0ddcbe7ea07ac750d4c79776bb6dc0c0ec28df7a4e50e59b995c4376005ab426"
AUDIT = "79e90178786f860baf2cce470d16bb1ac7e0dec52737ab9a90dfaff91e5cfff8"
PANEL = "a898c2a672bc23f9ed79909407a955256ece5b18effc66f9d0b5055bcd97b3b8"
PLAN = dict(seed=172365, draws=10000, min_gain=0.001, min_games=1000, alpha=0.05, batch=512)


def select(meta, receipt):
    names = [f"greedy-{i}" for i in range(140, 180)]
    entries = sorted((n, s) for n, s in meta["roles"]["dev"] if n in names)
    seeds = {s for n, s in entries}
    if (
        len(seeds) != 4036
        or len(entries) != 4036
        or hashlib.sha256(json.dumps(entries).encode()).hexdigest() != PANEL
        or seeds.intersection(s for n, s in meta["roles"]["train"])
        or any(seeds.intersection(s for n, s in receipt["roles"][role]) for role in ("train", "dev"))
    ):
        raise ValueError("wrong panel or overlapping seeds")
    pins = {
        k: {n: meta["config"][k][n] for n in names}
        for k in ("shard_revisions", "seed_sha256", "source_sha256", "seal_sha256")
    }
    return entries, dict(inputs=names, dev_modulus=20, dev_residue=19, **pins)


def eligible(g):
    if g[:, ref.GLOBAL, 11].any() or g[:, ref.GLOBAL - 3 : ref.GLOBAL, 8:18].any():
        raise ValueError("unexpected setup or opponent information")
    own = g[:, ref.GLOBAL - 4]
    vp = own[:, [6, 17]] * [10, 5]
    if not np.allclose(vp, np.rint(vp), atol=0.01) or (vp < 0).any():
        raise ValueError("invalid VP features")
    public, private = np.rint(vp).astype(int).T
    return public + private == 9, public


def auc(y, public, scores):
    """Concordance within exact public VP, pooling eligible pairs, splitting ties."""
    correct = pairs = 0
    for level in np.unique(public):
        use = public == level
        pos = scores[use & y]
        neg = np.sort(scores[use & ~y])
        pairs += len(pos) * len(neg)
        correct += (np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")).sum() / 2
    if not pairs:
        raise ValueError("no eligible pairs")
    return float(correct / pairs)


def summarize(y, public, scores, counts):
    if (
        scores.shape != (2, len(y))
        or not np.isfinite(scores).all()
        or public.shape != y.shape
        or y.dtype != bool
        or sum(counts) != len(y)
        or min(counts) < 0
        or not len(y)
    ):
        raise ValueError("unmatched predictions")
    p = np.exp(-np.logaddexp(0.0, -scores))
    loss = (p - y) ** 2
    brier = loss.mean(1)
    nll = (np.logaddexp(0.0, scores) - y * scores).mean(1)
    order = [auc(y, public, s) for s in scores]
    delta = np.bincount(np.repeat(np.arange(len(counts)), counts), weights=loss[0] - loss[1], minlength=len(counts))
    rows = np.column_stack((counts, delta))
    rng = np.random.default_rng(PLAN["seed"])
    draws = []
    for _ in range(PLAN["draws"] // 50):
        sums = rows[rng.integers(len(rows), size=(50, len(rows)))].sum(1)
        if not sums[:, 0].all():
            raise ValueError("empty resample")
        draws.extend(sums[:, 1] / sums[:, 0])
    lower = float(np.quantile(draws, PLAN["alpha"]))
    gain = float(brier[0] - brier[1])
    games = int(np.count_nonzero(counts))
    return dict(
        games=games,
        rows=len(y),
        arms=["linear", "tuned"],
        brier=brier.tolist(),
        nll=nll.tolist(),
        auc=order,
        gain=gain,
        lower=lower,
        advance=bool(
            games >= PLAN["min_games"]
            and gain >= PLAN["min_gain"]
            and lower > 0
            and nll[1] <= nll[0]
            and order[1] > order[0]
        ),
    )


@torch.no_grad()
def evaluate(model, tail, arms, archives, entries):
    graphs, histories, labels, points, counts = [], [], [], [], []
    for name, seed in entries:
        data = ref.unpack(archives[name].read(str(seed)))
        idx = ref.turn_rows(data)
        keep, public = eligible(data["graph"][idx])
        idx = idx[keep]
        counts.append(len(idx))
        if len(idx):
            graphs.append(data["graph"][idx])
            histories.append(data["history"][idx])
            labels.append(data["labels"][idx])
            points.append(public[keep])
    graph = torch.from_numpy(np.concatenate(graphs))
    history = torch.as_tensor(np.concatenate(histories), dtype=torch.long)
    scores = []
    peak = 0.0
    for i, n in ref.fixed_batches(len(graph), PLAN["batch"]):
        before, final = fit.tokens(model, graph[i], history[i])
        frozen = tail(before)
        torch.testing.assert_close(frozen, final, rtol=0, atol=2e-5)
        peak = max(peak, float((frozen - final).abs().max()))
        scores.append(torch.stack([ref.actor(arms.linear(frozen)), ref.actor(arms.tuned(arms.tail(before)))])[:, :n])
    labels = np.concatenate(labels)
    return dict(
        scores=torch.cat(scores, dim=1).double().numpy(),
        y=labels[:, 1] == 0,
        public=np.concatenate(points),
        masked=labels[:, 0] < 0,
        counts=np.array(counts),
    ), peak


def run(root, full, folder, prior, out):
    start = time.monotonic()
    rev = ref.source_revision()
    flags = {
        k: os.getenv(k)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    }
    if rev["dirty"] or ref.BACKEND != "cython" or set(flags.values()) != {"1"}:
        raise ValueError("requires clean single-thread Cython")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(PLAN["seed"])
    meta = ref.read(full / "DONE.json", ref.PARENT)
    receipt = ref.read(folder / "DONE.json", FIT)
    prev = ref.read(prior, AUDIT)
    entries, cfg = select(meta, receipt)
    model, digest = ref.load("full", full, ref.PARENT)
    if prev["fit"] != FIT or receipt["parent"] != ref.PARENT or receipt["checkpoint"] != digest:
        raise ValueError("wrong lineage")
    model.requires_grad_(False)
    tail = fit.Tail(model.global_attention)
    arms = torch.nn.ModuleDict(dict(linear=deepcopy(model.value), tuned=deepcopy(model.value), tail=deepcopy(tail)))
    raw = (folder / "critics.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["critics"]:
        raise ValueError("wrong weights")
    arms.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    arms.eval()
    out.mkdir()
    with ExitStack() as stack:
        archives, hashes, roles = ref.inventory(root, cfg, stack)
        if sorted(roles["dev"]) != entries:
            raise ValueError("changed DEV inventory")
        data, peak = evaluate(model, tail, arms, archives, entries)
    result = summarize(data["y"], data["public"], data["scores"], data["counts"])
    pins = {
        folder / "DONE.json": FIT,
        folder / "critics.pt": receipt["critics"],
        prior: AUDIT,
        full / "DONE.json": ref.PARENT,
        full / "epoch-1.pt": digest,
    }
    with ExitStack() as stack:
        if (
            ref.inventory(root, cfg, stack)[1:] != (hashes, roles)
            or rev != ref.source_revision()
            or any(ref.sha256(path) != pin for path, pin in pins.items())
        ):
            raise ValueError("changed inputs")

    def save(path):
        with path.open("wb") as f:
            np.savez(f, **data)

    ref.publish(out / "scores.npz", save)
    report = dict(
        result=result,
        source=rev,
        backend=ref.BACKEND,
        device="cpu",
        threads=flags,
        workers=1,
        plan=PLAN,
        parent=ref.PARENT,
        fit=FIT,
        audit=AUDIT,
        entries=entries,
        inputs=hashes,
        peak=peak,
        scores=ref.sha256(out / "scores.npz"),
        elapsed=time.monotonic() - start,
    )
    ref.publish(out / "DONE.json", lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(ref.sha256(out / "DONE.json"), result)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
