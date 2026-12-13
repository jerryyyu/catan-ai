"""Matched end-turn polish on reused internal Greedy DEV. #172 comment 7670509304."""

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
from torch import nn
from torch.nn import functional as F

from catan_ai.unified_graph_features import GLOBAL, PLAYER_START
from scripts import joint_scale_value as base
from scripts.joint_query import selected_tokens
from scripts.joint_yield_features import Production

PLAN = dict(
    seed=172383,
    epochs=6,
    lr=0.001,
    decay=0.01,
    clip=1.0,
    batch=2048,
    width=128,
    draws=4000,
    minimum=0.005,
    shards=[f"greedy-{i}" for i in range(4, 17)],
    panel="reused #309 internal DEV; exploratory only",
)


def inventory(root, done, stack):
    cfg = done["config"]
    names = PLAN["shards"]
    pins = {
        key: {n: cfg[key][n] for n in names}
        for key in ("shard_revisions", "seal_sha256", "seed_sha256", "source_sha256")
    }
    archives, hashes, roles = base.inventory(root, dict(inputs=names, dev_modulus=20, dev_residue=19, **pins), stack)
    for role, n in (("train", 24963), ("dev", 1314)):
        expected = {(name, s) for name, s in done["roles"][role] if name in names}
        if len(roles[role]) != n or set(roles[role]) != expected:
            raise ValueError("changed split")
    return archives, hashes, roles


@torch.no_grad()
def extract(model, archives, entries, device, *, pool=None):
    features = Production(base.board_layout()) if pool is None else None
    query = torch.full((PLAN["width"], 1), GLOBAL, dtype=torch.long, device=device)
    blocks = []
    counts = []
    for start in range(0, len(entries), 48):
        rows = []
        for name, seed in entries[start : start + 48]:
            data = base.unpack(archives[name].read(str(seed)))
            idx = base.turn_rows(data)
            counts.append(len(idx))
            rows.append(tuple(data[k][idx] for k in ("graph", "history", "labels")))
        g, h, y = (torch.from_numpy(np.concatenate(a)) for a in zip(*rows, strict=True))
        if g[:, GLOBAL, 11].any() or g[:, PLAYER_START + 1 : GLOBAL, 8:18].any():
            raise ValueError("unexpected setup counter or opponent-private input")
        own = g[:, PLAYER_START]
        points = (10 * own[:, 6]).round() + (5 * own[:, 17]).round()
        roots, extras = [], []
        for i, n in base.fixed_batches(len(g), PLAN["width"]):
            x, history = g[i].to(device), h[i].long().to(device)
            if pool is None:
                root = selected_tokens(model, x, history, query)[:, GLOBAL]
            else:
                root, other = pool(model, x, history)
                extras.append(other[:n].contiguous().cpu())
            if not blocks and not roots:
                reference = model.encode(x, history) if pool is None else selected_tokens(model, x, history, query)
                torch.testing.assert_close(root, reference[:, GLOBAL], atol=2e-5, rtol=2e-5)
            roots.append(root[:n].contiguous().cpu())
        extra = features(g).flatten(1) if pool is None else torch.cat(extras)
        blocks.append((torch.cat(roots), extra, y[:, 1].long(), points, y[:, 0] < 0))
        if start % 960 == 0:
            print("encoded", len(counts), sum(counts), flush=True)
    result = tuple(torch.cat(t) for t in zip(*blocks, strict=True))
    if not all(t.isfinite().all() for t in result) or not ((result[2] >= 0) & (result[2] < 4)).all():
        raise ValueError("invalid cache")
    return result, counts


class Readout(nn.Module):
    def __init__(self, parent, augment):
        super().__init__()
        self.linear = deepcopy(parent).requires_grad_(True)
        self.extra = nn.Linear(44, 4, bias=False) if augment else None
        if augment:
            nn.init.zeros_(self.extra.weight)

    def forward(self, x, f):
        z = self.linear(x)
        return z if self.extra is None else z + self.extra(f)


def fit(parent, data, *, heads=None):
    x, f, y, _, _ = data
    if heads is None:
        heads = nn.ModuleDict({k: Readout(parent, k == "production") for k in ("ordinary", "production")})
    opt = {k: torch.optim.AdamW(h.parameters(), lr=PLAN["lr"], weight_decay=PLAN["decay"]) for k, h in heads.items()}
    rng = torch.Generator().manual_seed(PLAN["seed"])
    for _ in range(PLAN["epochs"]):
        for i in torch.randperm(len(x), generator=rng).split(PLAN["batch"]):
            for k, h in heads.items():
                opt[k].zero_grad(set_to_none=True)
                F.cross_entropy(h(x[i], f[i]), y[i]).backward()
                nn.utils.clip_grad_norm_(h.parameters(), PLAN["clip"], error_if_nonfinite=True)
                opt[k].step()
    return heads


def compare(scores, labels, points, counts):
    if sum(counts) != len(labels) or min(counts) < 1 or not (points >= 7).any():
        raise ValueError("invalid game boundaries or empty late panel")
    metrics = {}
    losses = []
    for name in ("parent", "ordinary", "production"):
        z = scores[name].double()
        if z.shape != (len(labels), 4) or not z.isfinite().all():
            raise ValueError("bad scores")
        b = (z.softmax(1)[:, 0] - (labels == 0).double()).square()
        metrics[name] = dict(
            brier=b.mean().item(), late=b[points >= 7].mean().item(), nll=F.cross_entropy(z, labels).item()
        )
        if name != "parent":
            losses.append(np.add.reduceat(b.numpy(), np.cumsum([0, *counts[:-1]])))
    idx = np.random.default_rng(PLAN["seed"]).integers(len(counts), size=(PLAN["draws"], len(counts)))
    a, b = metrics["ordinary"], metrics["production"]
    denom = losses[0][idx].sum(1)
    if not denom.all():
        raise ValueError("zero baseline")
    lo, hi = np.quantile(1 - losses[1][idx].sum(1) / denom, [0.025, 0.975]).tolist()
    gain = 1 - b["brier"] / a["brier"]
    return dict(
        metrics=metrics,
        late_rows=int((points >= 7).sum()),
        relative_gain=gain,
        interval=[lo, hi],
        replicate=gain >= PLAN["minimum"] and lo > 0 and b["late"] <= a["late"] and b["nll"] <= a["nll"],
    )


def run(root, full, out, *, pool=None, fit_heads=fit, evaluate=compare, experiment=None):
    start = time.monotonic()
    rev = base.source_revision()
    flags = {
        k: os.environ.get(k)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    }
    if (
        rev["dirty"]
        or not rev["head"]
        or base.BACKEND != "cython"
        or set(flags.values()) != {"1"}
        or torch.get_num_threads() != 1
    ):
        raise ValueError("require clean single-thread Cython")
    torch.manual_seed(PLAN["seed"])
    receipt = full / "DONE.json"
    checkpoint = full / "epoch-1.pt"
    if base.sha256(receipt) != base.PARENT:
        raise ValueError("wrong parent")
    done = json.loads(receipt.read_bytes())
    digest = done["epochs"][0]["sha256"]
    raw = checkpoint.read_bytes()

    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("wrong checkpoint")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    model = base.JointModel(base.board_layout(), width=state["width"])
    model.load_state_dict(state["state_dict"])
    model.eval().requires_grad_(False)
    parent = deepcopy(model.value)
    model.to("mps")
    out.mkdir()
    with ExitStack() as stack:
        archives, hashes, roles = inventory(root, done, stack)
        train, train_counts = extract(model, archives, roles["train"], "mps", pool=pool)
        masked_train = int(train[-1].sum())
        heads = fit_heads(parent, train)
        del train
        path = out / "heads.pt"
        base.publish(path, lambda p: torch.save(heads.state_dict(), p))
        pin = base.sha256(path)
        (x, f, y, points, masked), counts = extract(model, archives, roles["dev"], "mps", pool=pool)
    with torch.no_grad():
        scores = dict(parent=parent(x), **{k: h(x, f) for k, h in heads.items()})
        result = evaluate(scores, y, points, counts)
    panel = out / "dev.pt"
    base.publish(
        panel, lambda p: torch.save(dict(scores=scores, labels=y, points=points, masked=masked, counts=counts), p)
    )
    with ExitStack() as stack:
        if (
            inventory(root, done, stack)[1:] != (hashes, roles)
            or base.sha256(receipt) != base.PARENT
            or base.sha256(checkpoint) != digest
            or base.sha256(path) != pin
            or base.source_revision() != rev
        ):
            raise ValueError("changed inputs")
    report = dict(
        plan=PLAN if experiment is None else experiment,
        source=rev,
        backend=base.BACKEND,
        flags=flags,
        device="MPS global queries, CPU readouts" if pool is None else "MPS all nodes, CPU readouts",
        parent=base.PARENT,
        checkpoint=digest,
        heads=pin,
        dev=base.sha256(panel),
        inputs=hashes,
        roles=roles,
        train_counts=train_counts,
        masked_train=masked_train,
        dev_rows=len(y),
        masked_dev=int(masked.sum()),
        seconds=time.monotonic() - start,
        result=result,
    )
    base.publish(out / "DONE.json", lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(base.sha256(out / "DONE.json"), result["replicate"])


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
