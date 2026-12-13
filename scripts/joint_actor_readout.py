"""Hybrid158 acting-seat outcome ablation. Preregistered in #172 comment 7672777806."""

from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_calibrated_student as prior

cache, f, t = prior.cache, prior.f, prior.t
GATE = dict(sample_seed=172406, min_gain=0.0005, seed=172391, draws=4000, use="independent replication only")


def indices(lengths, hybrid, rng):
    """Match within each game without inspecting outcomes. Column zero is the acting seat."""
    if (
        lengths.ndim != 1
        or not np.issubdtype(lengths.dtype, np.integer)
        or np.any(lengths <= 0)
        or hybrid.shape != (lengths.sum(), 4)
        or not np.isin(hybrid, [0, 1]).all()
    ):
        raise ValueError("invalid actor mask")
    selected = np.flatnonzero(hybrid[:, 0])
    matched = []
    start = 0
    for n in lengths:
        count = int(hybrid[start : start + n, 0].sum())
        if count:
            matched.extend(start + np.sort(rng.choice(n, count, replace=False)))
        start += n
    return dict(matched=np.asarray(matched, dtype=np.int64), hybrid=selected)


def fit_pair(head, x, y, masks):
    """One optimizer, two disjoint parameter sets, identical batch positions."""
    cfg = f.CONFIG
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if (
        x.ndim != 2
        or y.shape != (len(x), 4)
        or not torch.isfinite(x).all()
        or not ((y == 0) | (y == 1)).all()
        or not (y.sum(1) == 1).all()
    ):
        raise ValueError("invalid training data")
    heads = {key: deepcopy(head).requires_grad_(True) for key in masks}
    opt = torch.optim.AdamW(
        [p for layer in heads.values() for p in layer.parameters()], lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    rng = torch.Generator().manual_seed(cfg["seed"])
    ids = {k: torch.from_numpy(v) for k, v in masks.items()}
    for _ in range(cfg["epochs"]):
        for batch in torch.randperm(len(ids["hybrid"]), generator=rng).split(cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = 0
            for name, layer in heads.items():
                rows = ids[name][batch]
                loss = loss + torch.nn.functional.cross_entropy(layer(x[rows]), y[rows])
            if not torch.isfinite(loss):
                raise ValueError("diverged")
            loss.backward()
            opt.step()
    return heads


def train(folder, pins, primary, head):
    games = []
    parts = []
    for jobs, counts, data in cache.blocks(folder, pins, "train"):
        games.extend(counts.tolist())
        # Every handoff in one game has the same number of Hybrid158 players.
        np.testing.assert_array_equal(
            data["hybrid"].sum(1), np.repeat([j["pattern"].count("H") for j in jobs], counts[:, 2])
        )
        parts.append((data["x"], data["y"], data["hybrid"]))
    if games != primary["training"]:
        raise ValueError("changed games")
    x, y, h = (np.concatenate(v) for v in zip(*parts, strict=True))
    masks = indices(np.asarray(games)[:, 2], h, np.random.default_rng(GATE["sample_seed"]))
    if len(x) != 403960 or not len(masks["hybrid"]):
        raise ValueError("coverage")
    heads = fit_pair(head, x, y, masks)
    hashes = {name: hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest() for name, rows in masks.items()}
    return heads, dict(rows=len(masks["hybrid"]), indices=hashes)


def report(panels, baseline):
    if set(panels) != set(baseline):
        raise ValueError("panel coverage")
    out = {}
    for k, p in panels.items():
        ref = baseline[k]
        if (p["ends"], p["boards"]) != (ref["ends"], ref["boards"]):
            raise ValueError("changed DEV")
        scores = dict(p["metrics"])
        for name in ("outcome", "t12s"):
            cache.parity(scores[name], ref["metrics"][name])
        scores["hybrid"] = scores.pop("distilled")
        scores["matched"] = scores.pop("parent")
        gain = {key.replace("parent_", "matched_"): v for key, v in p["distilled_gain"].items()}
        variance = {}
        for name, m in scores.items():
            bias = sum(m["bin_error_sums"]) / p["ends"]
            variance[name] = m["actor_brier"] - bias**2
        out[k] = dict(boards=p["boards"], ends=p["ends"], metrics=scores, variance=variance, hybrid_gain=gain)
    return out


def replicate(panels):
    h = panels["driver_H"]
    g = h["hybrid_gain"]
    return bool(
        g["outcome_brier"]["delta"] >= GATE["min_gain"]
        and all(g[key + "_brier"]["ci95"][0] > 0 for key in ("matched", "outcome", "t12s"))
        and g["outcome_nll"]["delta"] >= 0
        and h["variance"]["hybrid"] < h["variance"]["t12s"]
    )


def run(full, original, folder, digest, out):
    start = time.monotonic()
    f.runtime()
    source = t.source_revision()
    done = t.pinned(folder / "DONE.json", digest)
    prior.validate(done)
    primary = t.pinned(original / "DONE.json", cache.PRIMARY)
    if (
        source["dirty"]
        or not source["head"]
        or primary["config"] != f.CONFIG
        or (f.panel.SEED, f.panel.DRAWS) != (GATE["seed"], GATE["draws"])
    ):
        raise ValueError("producer or recipe")
    model = f.parent(full)
    control = deepcopy(model)
    control.load_state_dict(f.load(original / "outcome.pt", primary["checkpoints"]["outcome"])["state_dict"])
    out.mkdir()
    heads, selection = train(folder, done["shards"], primary, model.value)
    hashes = {}
    for name, layer in heads.items():
        path = out / (name + ".pt")
        saved = f.load(f.checkpoint(full), f.FULL_MODEL)
        for key, v in layer.state_dict().items():
            saved["state_dict"]["value." + key] = v
        f.publish(path, lambda p, obj=saved: torch.save(obj, p))
        hashes[name] = t.sha256(path)
        restored = deepcopy(model)
        restored.load_state_dict(f.load(path, hashes[name])["state_dict"])
        heads[name] = restored.value
    arms = dict(parent=heads["matched"], outcome=control.value, distilled=heads["hybrid"])
    panels = report(cache.evaluate(folder, done["shards"], arms), primary["report"]["panels"])
    if (
        source != t.source_revision()
        or t.sha256(folder / "DONE.json") != digest
        or any(t.sha256(out / (k + ".pt")) != v for k, v in hashes.items())
    ):
        raise ValueError("changed source or inputs")
    t.write(
        out / "DONE.json",
        dict(
            source=source,
            cache=digest,
            primary=cache.PRIMARY,
            selection=selection,
            config=f.CONFIG,
            gate=GATE,
            panels=panels,
            replicate=replicate(panels),
            checkpoints=hashes,
            backend=t.BACKEND,
            workers=1,
            threads=1,
            seconds=time.monotonic() - start,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4], Path(sys.argv[5]))
