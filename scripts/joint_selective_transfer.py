"""Descriptive transfer check on reused Full500 DEV games outside the selective fit."""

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

from scripts import joint_selective_audit as audit

fit, ref = audit.fit, audit.ref
AUDIT = "ead54f0a5a8c7b89f4853075318353e505339d5e"
PANEL = "6db526d7cefce6e170f309e9c6e7b7382a5510c61866028862601f833a95a04d"
SOURCES = ("greedy", "milestone", "public", "t10", "t13", "t14")


def select(meta, receipt):
    groups = {}
    for k in SOURCES:
        rows = [
            (n, s) for n, s in meta["roles"]["dev"] if n.startswith(k + "-") and (k != "greedy" or n == "greedy-120")
        ]
        groups[k] = sorted(rows, key=lambda r: (int(r[0].split("-")[1]), r[1]))[:64]
    entries = sum(groups.values(), [])
    seeds = {s for _, s in entries}
    if (
        len(seeds) != 384
        or hashlib.sha256(json.dumps(entries).encode()).hexdigest() != PANEL
        or seeds.intersection(s for _, s in meta["roles"]["train"])
        or any(seeds.intersection(s for _, s in receipt["roles"][role]) for role in ("train", "dev"))
    ):
        raise ValueError("invalid transfer split")
    cfg = meta["config"]
    names = sorted({n for n, _ in entries})
    pins = {
        k: {n: cfg[k][n] for n in names} for k in ("shard_revisions", "seed_sha256", "source_sha256", "seal_sha256")
    }
    return groups, dict(inputs=names, dev_modulus=20, dev_residue=19, **pins)


def canonical(graph, idx):
    g = graph[idx].copy()
    setup = g[:, ref.GLOBAL, 11]
    if not len(g) or not np.isin(setup, [0, 1]).all() or g[:, ref.GLOBAL - 3 : ref.GLOBAL, 8:18].any():
        raise ValueError("invalid setup or private channels")
    changed = np.count_nonzero(setup)
    setup[:] = 0
    return g, changed


def flags(summary):
    return [
        key
        for key, v in zip(summary["metrics"], summary["lower"][0], strict=True)
        if key in ("actor_brier", "opponent_contribution") and v > 0
    ]


@torch.no_grad()
def evaluate(model, tail, arms, archives, entries):
    graphs, histories, winners, counts = [], [], [], []
    changed = 0
    for n, s in entries:
        data = ref.unpack(archives[n].read(str(s)))
        idx = ref.turn_rows(data)
        g, c = canonical(data["graph"], idx)
        changed += c
        graphs.append(g)
        histories.append(data["history"][idx])
        winners.append(data["labels"][idx, 1])
        counts.append(len(idx))
    x = torch.from_numpy(np.concatenate(graphs))
    h = torch.as_tensor(np.concatenate(histories), dtype=torch.long)
    device = model.node_position.device
    batches = []
    peak = 0.0
    for i, size in ref.fixed_batches(len(x), fit.PLAN["encoder_batch"]):
        before, final = fit.tokens(model, x[i].to(device), h[i].to(device))
        frozen = tail(before)
        torch.testing.assert_close(frozen, final, rtol=0, atol=0.001)
        peak = max(peak, (frozen - final).abs().max().item())
        batches.append(
            torch.stack([torch.stack([arms.linear(t), arms.tuned(t)]) for t in (frozen, arms.tail(before))])[
                :, :, :size
            ]
        )
    logits = torch.cat(batches, dim=2).numpy()
    m = audit.summarize(audit.losses(logits, np.concatenate(winners)), counts)
    return dict(summary=m, flags=flags(m), counts=counts, normalized=int(changed), peak=peak)


@torch.no_grad()
def run(root, full, folder, pin, prior, prior_pin, out):
    start = time.monotonic()
    audit.refuse_existing(out)
    rev = ref.source_revision()
    if rev["dirty"] or ref.BACKEND != "cython" or not torch.backends.mps.is_available():
        raise ValueError("requires clean Cython MPS")
    torch.set_num_threads(1)
    meta = ref.read(full / "DONE.json", ref.PARENT)
    receipt = ref.read(folder / "DONE.json", pin)
    prev = ref.read(prior, prior_pin)
    model, digest = ref.load("full", full, ref.PARENT)
    if (
        prev["revision"] != dict(head=AUDIT, dirty=False)
        or prev["fit"] != pin
        or prev["games"] != 1314
        or prev["backend"] != "cython"
        or receipt["revision"] != dict(head=audit.PRODUCER, dirty=False)
        or receipt["backend"] != "cython"
        or receipt["parent"] != ref.PARENT
        or receipt["checkpoint"] != digest
        or receipt["plan"] != fit.PLAN
    ):
        raise ValueError("wrong fit or prior audit")
    groups, cfg = select(meta, receipt)
    model.requires_grad_(False)
    tail = fit.Tail(model.global_attention)
    arms = torch.nn.ModuleDict(dict(linear=deepcopy(model.value), tuned=deepcopy(model.value), tail=deepcopy(tail)))
    raw = (folder / "critics.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["critics"]:
        raise ValueError("changed critics")
    arms.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    arms.eval()
    model.to("mps")
    with ExitStack() as stack:
        archives, hashes, roles = ref.inventory(root, cfg, stack)
        if not set(sum(groups.values(), [])).issubset(roles["dev"]):
            raise ValueError("DEV membership mismatch")
        panels = {k: evaluate(model, tail, arms, archives, group) for k, group in groups.items()}
    pins = {
        folder / "DONE.json": pin,
        prior: prior_pin,
        full / "DONE.json": ref.PARENT,
        folder / "critics.pt": receipt["critics"],
        full / "epoch-1.pt": digest,
    }
    with ExitStack() as stack:
        if (
            ref.inventory(root, cfg, stack)[1:] != (hashes, roles)
            or ref.source_revision() != rev
            or any(ref.sha256(path) != v for path, v in pins.items())
        ):
            raise ValueError("changed input")
    result = dict(
        revision=rev,
        backend=ref.BACKEND,
        fit=pin,
        audit=prior_pin,
        parent=ref.PARENT,
        inputs=hashes,
        panels=panels,
        groups=groups,
        batch=fit.PLAN["encoder_batch"],
        elapsed=time.monotonic() - start,
    )
    ref.publish(out, lambda p: p.write_text(json.dumps(result, allow_nan=False)))
    print(ref.sha256(out))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]), sys.argv[6], Path(sys.argv[7]))
