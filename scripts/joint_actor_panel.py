"""Supplement #172 pilot receipts with matched acting-seat loss. Reused DEV only."""

from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_order_panel as q
from scripts.joint_query import selected_tokens

d = q.d
MODES = {
    "order": q.order.ARMS,
    "placement": ("control", "placement"),
    "aux": q.order.AUX,
    "handoff": ("aux_control", "handoff"),
    "rate": ("aux_control", "slow_encoder"),
    "order-rate": ("aux_control", "slow_encoder", "cpu_shuffle", "slow_shuffle"),
    "uniform": ("aux_control", "uniform_placement"),
    "input-rate": ("aux_control", "slow_input"),
}
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")


def losses(logits, y):
    """Binary actor and conditional opponent losses, with zero opponent term on actor wins."""
    z = logits.double()
    if z.shape != (len(y), 4) or not torch.isfinite(z).all() or not ((0 <= y) & (y < 4)).all():
        raise ValueError("invalid four-seat prediction")
    margin = z[:, 0] - z[:, 1:].logsumexp(1)
    binary = torch.nn.functional.softplus(torch.where(y == 0, -margin, margin))
    opponent = torch.nn.functional.cross_entropy(z[:, 1:], y - 1, ignore_index=-1, reduction="none")
    torch.testing.assert_close(binary + opponent, torch.nn.functional.cross_entropy(z, y, reduction="none"))
    return torch.stack((binary, opponent, margin.sigmoid()), 1).numpy()


def calibration(prob, win):
    """Ten fixed equal-width bins, with 1 included in the final bin."""
    if not np.all((0 <= prob) & (prob <= 1)) or not len(prob):
        raise ValueError("invalid probabilities")
    errors = prob - win
    bins = np.minimum((prob * 10).astype(int), 9)
    n = np.bincount(bins, minlength=10)
    predicted = np.bincount(bins, weights=prob, minlength=10)
    observed = np.bincount(bins, weights=win, minlength=10)
    return dict(
        count=n.tolist(),
        expected_wins=predicted.tolist(),
        wins=observed.tolist(),
        ece=np.abs(predicted - observed).sum() / len(prob),
        bias=errors.mean(),
        centered_mse=errors.var(),
        brier=(errors**2).mean(),
    )


def summarize(ids, vp, actor_win, t12s, predictions, games):
    if not np.all((0 < t12s) & (t12s < 1)) or not np.isin(actor_win, [0, 1]).all():
        raise ValueError("invalid actor reference")
    baseline = -np.log(np.where(actor_win, t12s, 1 - t12s))
    draws = np.random.default_rng(172307).multinomial(games, np.full(games, 1 / games), 4000)
    result = {}
    for key, mask in (("all", vp >= 0), ("late", vp >= 7)):

        def group(x, mask=mask):
            return np.bincount(ids[mask], weights=x[mask], minlength=games)

        count = group(np.ones(len(ids)))
        den = draws @ count
        if den.min() <= 0 or not (actor_win[mask] == 0).any():
            raise ValueError("insufficient panel")

        def ci(x, group=group, count=count, den=den):
            sums = group(x)
            return [sums.sum() / count.sum(), *np.quantile((draws @ sums) / den, [0.025, 0.975]).tolist()]

        stats = {}
        parent = predictions["parent"]
        for name, row in predictions.items():
            actor, opp, prob = row.T
            stats[name] = dict(
                actor=actor[mask].mean(),
                opponent=opp[mask].mean(),
                conditional=opp[mask].sum() / (actor_win[mask] == 0).sum(),
                four_seat=(actor + opp)[mask].mean(),
                actor_vs_t12s=ci(actor - baseline),
                actor_vs_parent=ci(actor - parent[:, 0]),
                opponent_vs_parent=ci(opp - parent[:, 1]),
                actor_brier_vs_t12s=ci((prob - actor_win) ** 2 - (t12s - actor_win) ** 2),
                actor_bias=ci(prob - actor_win),
                calibration=calibration(prob[mask], actor_win[mask]),
            )
            # Use the same game draws for all endpoints. Quantiles of the
            # four-seat contrast must be computed after summing both terms.
            matched = {}
            for ref in ("control", "aux_control", "slow_encoder", "cpu_shuffle"):
                if ref == name or ref not in predictions or name == "parent":
                    continue
                da = actor - predictions[ref][:, 0]
                do = opp - predictions[ref][:, 1]
                matched[ref] = dict(actor=ci(da), opponent=ci(do), four_seat=ci(da + do))
            stats[name]["paired_loss_delta"] = matched
        result[key] = dict(
            rows=int(count.sum()),
            games=int((count > 0).sum()),
            actor_losses=int((actor_win[mask] == 0).sum()),
            t12s=baseline[mask].mean(),
            t12s_calibration=calibration(t12s[mask], actor_win[mask]),
            models=stats,
        )
    return result


@torch.inference_mode()
def evaluate(ref, base, snapshots):
    target = json.loads(q.read(ref / "eval1.json", q.CFG["end"]))
    models = {}
    for name, raw in snapshots.items():
        model = d.JointModel(d.board_layout(), width=64)
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"])
        models[name] = model.eval()
    meta, batch = [], []
    rows = {name: [] for name in models}
    parity = {name: dict(violations=0, flips=0, max_abs=0.0) for name in models}

    def flush():
        graph = torch.from_numpy(np.stack([a for a, _, _ in batch]))
        history = torch.tensor(np.stack([b for _, b, _ in batch]), dtype=torch.long)
        y = torch.tensor([c for _, _, c in batch], dtype=torch.long)
        idx = torch.full((len(batch), 1), d.GLOBAL, dtype=torch.long)
        for name, model in models.items():
            dense = model.value(model.encode(graph, history)[:, d.GLOBAL])
            fast = model.value(selected_tokens(model, graph, history, idx)[:, d.GLOBAL])
            if not torch.isfinite(fast).all():
                raise ValueError("invalid selected logits")
            audit = parity[name]
            audit["violations"] += int((~torch.isclose(fast, dense, atol=2e-5, rtol=2e-5)).sum())
            audit["flips"] += int((fast.argmax(1) != dense.argmax(1)).sum())
            audit["max_abs"] = max(audit["max_abs"], float((fast - dense).abs().max()))
            rows[name].append(losses(dense, y))
        batch.clear()

    with ExitStack() as stack:
        archives, hashes, roles = d.inventory(ref / "input", q.recipe("scale"), stack)
        entries = sorted((k, s) for k, s in roles["dev"] if k.startswith("greedy-"))
        if (
            len(entries) != 401
            or hashes != target["inputs"]
            or not set(entries) <= set(map(tuple, base["roles"]["dev"]))
            or any(hashes[k] != base["inputs"][k] for k, _ in entries)
            or set(target["games"]) != {str(s) for _, s in entries}
        ):
            raise ValueError("unmatched DEV games")
        for j, (name, seed) in enumerate(entries):
            data = d.unpack(archives[name].read(str(seed)))
            d.normalize(data["graph"])
            for i, refrow in zip(d.turn_rows(data), target["games"][str(seed)], strict=True):
                if i != refrow["index"] or refrow["winner"] != data["labels"][i, 1]:
                    raise ValueError("unmatched handoff")
                meta.append((j, refrow["points"], int(refrow["winner"] == 0), refrow["t12s"]))
                batch.append((data["graph"][i], data["history"][i], refrow["winner"]))
                if len(batch) == 128:
                    flush()
    if batch:
        flush()
    pred = {name: np.concatenate(v) for name, v in rows.items()}
    stats = summarize(*map(np.asarray, zip(*meta)), pred, len(entries))
    if stats["all"]["rows"] != 25476 or stats["late"]["rows"] != 2845:
        raise ValueError("unexpected coverage")
    np.testing.assert_allclose(stats["all"]["models"]["parent"]["four_seat"], 1.18041848, atol=2e-6, rtol=0)
    return stats, parity


def run(mode, ref, parent, runs, pins, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    revision = d.source_revision()
    flags = {k: os.environ[k] for k in THREADS}
    if d.BACKEND != "cython" or revision["dirty"] or set(flags.values()) != {"1"}:
        raise ValueError("requires clean single-thread Cython")
    arms = MODES[mode]
    base, snapshots = q.inputs(parent, runs, pins, arms)
    stats, parity = evaluate(ref, base, snapshots)
    if revision != d.source_revision():
        raise ValueError("source changed")
    receipt = dict(
        mode=mode,
        source=revision,
        reference=q.CFG["end"],
        parent=d.PARENT,
        training=dict(zip(arms, pins, strict=True)),
        paired_design=dict(unit="game", seed=172307, draws=4000, quantiles=[0.025, 0.975],
                           delta="model minus reference, lower is better", role="descriptive DEV"),
        workers=1,
        flags=flags,
        backend=d.BACKEND,
        path="dense CPU reference and root-query parity, batch 128",
        parity=parity,
        selected_parity_ok=all(not (r["violations"] or r["flips"]) for r in parity.values()),
        metrics=stats,
        elapsed=time.monotonic() - start,
    )
    d.publish(out, lambda p: p.write_text(json.dumps(receipt, allow_nan=False)))


if __name__ == "__main__":
    mode, ref, parent, runs, *pins, out = sys.argv[1:]
    run(mode, Path(ref), Path(parent), Path(runs), pins, Path(out))
