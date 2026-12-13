"""Fresh TRAIN-only lineup ablation for #172 comment 7671176363. No DEV or selection gates."""

from copy import deepcopy
from hashlib import sha256
import json

import torch

from scripts import joint_mixed_fit as fit

QUOTAS = {"pure": {"GGGG": 192}, "mixed": {"HGGG": 110, "HHGG": 28, "HGHG": 27, "HHHG": 27}}
PINS = {
    "pure": "f2f12241b33495ea1abb320601fad1cbd83b8860873fc62463320893f9fbb022",
    "mixed": "0fe9239a763fe416976cf22f37e6a819e15d485c4196ec15aaed057e7f6d64a8",
}
BOARDS_PER_STEP = 4


def schedule():
    return [job for i in range(32) for job in fit.pilot.expected(i).values() if job["role"] == "train"]


def selection():
    jobs = schedule()
    groups = {}
    for arm, quotas in QUOTAS.items():
        seeds = set()
        for pattern, count in quotas.items():
            eligible = {j["seed"] for j in jobs if j["pattern"] == pattern}
            seeds.update(sorted(eligible, key=lambda s: sha256(f"mix-control-172-v1:{s}".encode()).digest())[:count])
        rows = sorted((j["seed"], j["rotation"], j["pattern"], j["role"]) for j in jobs if j["seed"] in seeds)
        if len(seeds) != 192 or sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest() != PINS[arm]:
            raise ValueError("changed lineup selection")
        groups[arm] = sorted(seeds)
    if set(groups["pure"]).intersection(groups["mixed"]):
        raise ValueError("shared TRAIN board")
    return groups


def ranges(games, size):
    """Require the complete ordered #393 encode stream before slicing out whole boards."""
    jobs = schedule()
    if len(games) != len(jobs):
        raise ValueError("missing games")
    spans = {}
    offset = 0
    for (s, r, n), job in zip(games, jobs, strict=True):
        if (s, r) != (job["seed"], job["rotation"]) or type(n) is not int or n <= 0:
            raise ValueError("wrong game or length")
        if r == 0:
            start = offset
        offset += n
        if r == 3:
            spans[s] = slice(start, offset)
    if offset != size or len(spans) != 1536:
        raise ValueError("missing rows")
    return spans


def train(layer, games, x, hard, soft):
    """Four independent heads, same permutation of board indices and same number of updates."""
    groups = selection()
    spans = ranges(games, len(x))
    if (
        x.ndim != 2
        or not torch.isfinite(x).all()
        or x.requires_grad
        or hard.shape != soft.shape
        or hard.shape != (len(x), 4)
        or not ((hard == 0) | (hard == 1)).all()
        or not (hard.sum(1) == 1).all()
        or not torch.allclose(soft.sum(1), torch.ones_like(soft[:, 0]), atol=1e-6, rtol=0)
        or (soft < 0).any()
        or (soft + 1e-6 < hard * (1 - fit.CONFIG["teacher"])).any()
    ):
        raise ValueError("invalid training tensors")
    heads = {arm: [deepcopy(layer).requires_grad_(True) for _ in range(2)] for arm in groups}
    params = [p for pair in heads.values() for head in pair for p in head.parameters()]
    opt = torch.optim.AdamW(params, lr=fit.CONFIG["lr"], weight_decay=fit.CONFIG["weight_decay"])
    rng = torch.Generator().manual_seed(fit.CONFIG["seed"])
    for _ in range(fit.CONFIG["epochs"]):
        for batch in torch.randperm(192, generator=rng).split(BOARDS_PER_STEP):
            opt.zero_grad(set_to_none=True)
            for arm, seeds in groups.items():
                for i in batch.tolist():
                    span = spans[seeds[i]]
                    # Each board contributes one mean, irrespective of the lengths of its four games.
                    loss = sum(fit.student.paired_losses(heads[arm], x[span], (hard[span], soft[span]))) / len(batch)
                    if not torch.isfinite(loss):
                        raise ValueError("diverged")
                    loss.backward()
            opt.step()
    return {arm: dict(zip(("outcome", "distilled"), pair, strict=True)) for arm, pair in heads.items()}
