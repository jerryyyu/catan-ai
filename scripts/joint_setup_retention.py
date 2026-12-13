"""Supplement the sealed #399 family with setup road and settlement policy losses.

The placement route only scores settlements. Use graph phases for setup and
include only supervised decisions, just as in joint_dense.metrics. These
descriptive comparisons do not modify the original gates.
"""

from contextlib import ExitStack
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_order_panel as q

d = q.d
MODES = {
    "order": ("98e5073a8dc7e8045717e6ee8b8bff841f92ea01", q.order.ARMS),
    "placement": ("0190ca9cd1b7fdd6cc734876f1f3b5d318480f52", ("control", "placement")),
    "aux": ("4dfc5c513d19f56847c29793e4087bba8858fcfe", q.order.AUX),
    "handoff": ("766bd8a5d3eb34d4e1f7c2c47df25de357a316ed", ("aux_control", "handoff")),
}


def phases(x, label):
    if (label < 0).any():
        raise ValueError("masked action")
    placement, road = x[0][:, d.GLOBAL, d.SETUP].bool().T
    route = x[2][torch.arange(len(label)), label, 5]
    if (
        not (placement ^ road).all()
        or not torch.equal(route == d.HEADS.index("placement"), placement)
        or not torch.equal(route == d.HEADS.index("policy"), road)
    ):
        raise ValueError("unexpected setup route")
    return road.long()


def decisions(data):
    valid = data["labels"][:, 0] >= 0
    setup = data["graph"][:, d.GLOBAL, d.SETUP].any(1)
    for i in np.flatnonzero(valid & setup):
        start, stop = data["offsets"][i : i + 2]
        yield (
            data["graph"][i].copy(),
            data["history"][i].copy(),
            data["actions"][start:stop].copy(),
            data["labels"][i].copy(),
            data["belief"][i].copy(),
        )


def check_batch(selected, dense, mask, labels, audit):
    if selected.shape != dense.shape or selected.shape != mask.shape:
        raise ValueError("misaligned setup logits")
    if (labels < 0).any() or not mask[torch.arange(len(labels)), labels].all():
        raise ValueError("illegal setup label")
    a, b = selected[mask], dense[mask]
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("nonfinite legal setup logits")
    flips = selected.argmax(1) != dense.argmax(1)
    for logits in (selected, dense):
        if not mask[torch.arange(len(labels)), logits.argmax(1)].all():
            raise ValueError("illegal setup choice")
    audit["choices"] += len(labels)
    audit["legal_logits"] += len(a)
    audit["flips"] += int(flips.sum())
    audit["violations"] += int((~torch.isclose(a, b, atol=2e-5, rtol=2e-5)).sum())
    audit["max_abs"] = max(audit["max_abs"], float((a - b).abs().max()))


@torch.inference_mode()
def score(entries, archives, models):
    ids, rows = [], []
    parity = {name: dict(choices=0, legal_logits=0, flips=0, violations=0, max_abs=0.) for name in models}
    for j, (name, seed) in enumerate(entries):
        for row in decisions(d.unpack(archives[name].read(str(seed)))):
            ids.append(j)
            rows.append(row)
    totals = np.zeros((len(entries), 2, len(models) + 1))
    for start in range(0, len(rows), 128):
        batch = rows[start : start + 128]
        x, y, idx = d.selected_batch(batch, "cpu")
        labels = y["policy"]
        group = (ids[start : start + 128], phases(x, labels).numpy())
        np.add.at(totals[:, :, 0], group, 1)
        for column, (name, m) in enumerate(models.items(), 1):
            logits = d.forward(m, *x, idx)["policy"]
            dense = m(*x)["policy"]
            check_batch(logits, dense, x[3], labels, parity[name])
            loss = torch.nn.functional.cross_entropy(dense, labels, reduction="none")
            np.add.at(totals[:, :, column], group, loss.numpy())
    return totals, parity


def summarize(totals, names):
    if (
        totals.ndim != 3
        or totals.shape[1:] != (2, len(names) + 1)
        or len(totals) < 2
        or not np.isfinite(totals).all()
        or (totals < 0).any()
        or (totals[:, :, 0] <= 0).any()
    ):
        raise ValueError("incomplete setup panel")
    n = len(totals)
    draws = np.random.default_rng(172307).multinomial(n, np.full(n, 1 / n), 4000)
    report = {}
    for phase, a in [("settlement", totals[:, 0]), ("road", totals[:, 1]), ("setup", totals.sum(1))]:
        count, *losses = a.sum(0)
        report[phase] = dict(count=int(count), nll=dict(zip(names, losses / count, strict=True)))
        for ref in (0, 1):
            if losses[ref] <= 0:
                raise ValueError("zero reference loss")
            result = {}
            for j in range(ref + 1, len(names)):
                delta = (draws @ a[:, j + 1]) / (draws @ a[:, ref + 1]) - 1
                result[names[j]] = dict(
                    relative=losses[j] / losses[ref] - 1,
                    ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
                    above_one_percent=bool(losses[j] > 1.01 * losses[ref]),
                )
            report[phase]["vs_" + names[ref]] = result
    return report


def run(mode, ref, parent, runs, panel, pin, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    revision = d.source_revision()
    head, arms = MODES[mode]
    data = json.loads(q.read(panel / "DONE.json", pin))
    if (
        revision["dirty"]
        or d.BACKEND != "cython"
        or data["revision"] != dict(head=head, dirty=False)
        or data["reference"] != q.CFG["end"]
        or data["parent"] != d.PARENT
        or set(data["receipts"]) != set(arms)
    ):
        raise ValueError("wrong panel")
    base, snapshots = q.inputs(parent, runs, [data["receipts"][a] for a in arms], arms)
    models = {}
    for name, raw in snapshots.items():
        model = d.JointModel(d.board_layout(), width=64)
        model.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"])
        models[name] = model.eval()
    target = json.loads(q.read(ref / "eval1.json", q.CFG["end"]))
    with ExitStack() as stack:
        archives, hashes, roles = d.inventory(ref / "input", q.recipe("scale"), stack)
        entries = sorted((k, s) for k, s in roles["dev"] if k.startswith("greedy-"))
        if (
            len(entries) != 401
            or hashes != target["inputs"]
            or not set(entries) <= set(map(tuple, base["roles"]["dev"]))
            or any(hashes[k] != base["inputs"][k] for k, _ in entries)
            or set(data["games"]) != {str(s) for _, s in entries}
        ):
            raise ValueError("unmatched DEV games")
        totals, parity = score(entries, archives, models)
    names = list(models)
    result = summarize(totals, names)
    if result["settlement"]["count"] != data["counts"]["route_placement"] or revision != d.source_revision():
        raise ValueError("panel mismatch")
    for name in names:
        np.testing.assert_allclose(
            result["settlement"]["nll"][name], data["metrics"][name]["route_placement"], atol=2e-6, rtol=0
        )
    receipt = dict(
        source=revision,
        panel=pin,
        mode=mode,
        workers=1,
        threads=1,
        backend=d.BACKEND,
        names=names,
        reference_path="dense",
        parity=parity,
        selected_parity_ok=all(not (a["violations"] or a["flips"]) for a in parity.values()),
        summary=result,
        seconds=time.monotonic() - start,
        games={s: r.tolist() for (_, s), r in zip(entries, totals, strict=True)},
    )
    d.publish(out, lambda path: path.write_text(json.dumps(receipt, allow_nan=False)))


if __name__ == "__main__":
    mode, ref, parent, runs, panel, pin, out = sys.argv[1:]
    run(mode, Path(ref), Path(parent), Path(runs), Path(panel), pin, Path(out))
