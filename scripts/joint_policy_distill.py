"""Conditional, non-offer Greedy policy pilot (#172 issue comment 7666559949)."""

from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import sys
import time
import json
import io
import hashlib
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

from scripts import joint_fit as fit
from scripts.joint_teacher_targets import PILOT, MENU, pinned

PARENT = "d94855695609aa21ded98fdc230decb9a3f8cacf25b6d81029b50505eb9ef4e8"
PRODUCER = "253d4e4a402eb99660a6e7a7070c779a0756cb2f"
CONFIG = dict(
    seed=172347, temperature=4.0, epochs=4, batch=256, encoder_batch=128, lr=0.0001, weight_decay=0.01
)
DEV = {f"greedy-{i}" for i in range(21, 31)}
TRAIN = "greedy-4"
ROUTE = fit.HEADS.index("policy")


def prefix(actions):
    ordinary = actions[:, 5] == ROUTE
    n = int(ordinary.sum())
    # Confirmation polls also have the actions phase in the graph.
    if (actions[:, 1] == fit.KINDS.index("settle")).all() and (
        actions[:, 5] == fit.HEADS.index("confirmation")
    ).all():
        return 0
    if (
        not ordinary[:n].all()
        or (actions[:n, 1] >= fit.KINDS.index("offer_trade")).any()
        or not (actions[n:, 1] == fit.KINDS.index("offer_trade")).all()
        or not (actions[n:, 5] == fit.HEADS.index("proposal")).all()
    ):
        raise ValueError("unexpected action order")
    return n


def select(data, targets):
    phase = data["graph"][:, fit.GLOBAL, fit.PHASES.index("actions")]
    if targets is None:
        targets = [(i, int(data["labels"][i, 0]), None) for i in np.flatnonzero(phase)]
    previous = -1
    for i, pick, teacher in targets:
        if i <= previous or not phase[i] or data["labels"][i, 0] != pick:
            raise ValueError("wrong row")
        previous = i
        lo, hi = data["offsets"][i : i + 2]
        actions = data["actions"][lo:hi]
        n = prefix(actions)
        if teacher is None:
            if n < 2 or not 0 <= pick < n:
                continue
        elif (
            n < 2
            or not 0 <= pick < n
            or len(teacher) != n
            or not np.isfinite(teacher).all()
            or teacher[pick] != max(teacher)
        ):
            raise ValueError("unaligned teacher")
        yield (
            (data["graph"][i], data["history"][i], actions[:n], data["labels"][i], data["belief"][i]),
            teacher,
        )


@torch.no_grad()
def encode(model, rows):
    # Capture policy inputs through the exact model path, without scoring offers.
    width = CONFIG["encoder_batch"]
    x, y = fit.tensors(rows + [rows[-1]] * (width - len(rows)), "cpu")
    graph, history, actions, mask = x
    saved = []
    hook = model.policy.register_forward_pre_hook(lambda _, args: saved.append(args[0]))
    try:
        scores = model.policy_logits(model.encode(graph, history), actions, mask)
    finally:
        hook.remove()
    (tokens,) = saved
    flat = tokens[mask]
    torch.testing.assert_close(model.policy(flat)[:, ROUTE], scores[mask], rtol=2e-5, atol=2e-5)
    return flat[: int(mask[: len(rows)].sum())].clone()


def panel(model, archives, entries, targets=None):
    features, choices, lengths, ids, soft = [], [], [], [], []
    batch = []
    for j, (name, seed) in enumerate(entries):
        data = fit.unpack(archives[name].read(str(seed)))
        teacher = None if targets is None else targets[str(seed)]
        if targets is not None and any(row[2] is None for row in teacher):
            raise ValueError("missing logits")
        for row, label in select(data, teacher):
            batch.append(row)
            choices.append(int(row[3][0]))
            lengths.append(len(row[2]))
            ids.append(j)
            if label is not None:
                soft.extend(label)
            if len(batch) == CONFIG["encoder_batch"]:
                features.append(encode(model, batch))
                batch = []
    if batch:
        features.append(encode(model, batch))
    if set(ids) != set(range(len(entries))) or (targets is not None and len(ids) != 26912):
        raise ValueError("incomplete panel")
    return (
        torch.cat(features),
        torch.tensor(choices),
        torch.tensor(lengths),
        np.array(ids),
        torch.tensor(soft),
    )


def batches(panel, order):
    x, y, n, _, soft = panel
    offsets = n.cumsum(0) - n
    for idx in order.split(CONFIG["batch"]):
        col = torch.arange(n[idx].max())
        mask = col < n[idx, None]
        take = (offsets[idx, None] + col)[mask]
        yield idx, x[take], mask, y[idx], soft[take] if soft.numel() else None


def logits(head, x, mask):
    flat = head(x)[:, ROUTE]
    return flat.new_full(mask.shape, torch.finfo(flat.dtype).min).masked_scatter(mask, flat)


def objective(scores, y, mask, teacher, *, temperature=None, weight=0.5):
    hard = F.cross_entropy(scores, y)
    if teacher is None:
        return hard
    t = CONFIG["temperature"] if temperature is None else temperature
    target = scores.new_full(mask.shape, torch.finfo(scores.dtype).min).masked_scatter(mask, teacher)
    kl = F.kl_div((scores / t).log_softmax(1), (target / t).softmax(1), reduction="batchmean")
    if weight == 0.5:  # Preserve the original operation order for exact replay.
        return 0.5 * (hard + t * t * kl)
    return (1 - weight) * hard + weight * (t * t * kl)


def train(parent, data, mixed, *, temperature=None, weight=0.5):
    layer = deepcopy(parent).requires_grad_(True)
    opt = torch.optim.AdamW(layer.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    gen = torch.Generator().manual_seed(CONFIG["seed"])
    for _ in range(CONFIG["epochs"]):
        for _, x, mask, y, teacher in batches(data, torch.randperm(len(data[1]), generator=gen)):
            opt.zero_grad(set_to_none=True)
            loss = objective(
                logits(layer, x, mask),
                y,
                mask,
                teacher if mixed else None,
                temperature=temperature,
                weight=weight,
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            opt.step()
    return layer


@torch.no_grad()
def evaluate(head, data):
    ids = data[3]
    results = np.zeros((int(ids.max()) + 1, 4))
    for idx, x, mask, y, _ in batches(data, torch.arange(len(ids))):
        scores = logits(head, x, mask)
        top = torch.argsort(scores, descending=True, stable=True)
        rows = torch.stack(
            (
                torch.ones_like(y),
                top[:, 0] == y,
                (top[:, :3] == y[:, None]).any(1),
                F.cross_entropy(scores, y, reduction="none"),
            ),
            1,
        )
        np.add.at(results, ids[idx.numpy()], rows.numpy())
    return results


def compare(parent, hard, mixed):
    if (
        not np.isfinite([parent, hard, mixed]).all()
        or (parent[:, 0] <= 0).any()
        or any(not np.array_equal(parent[:, 0], a[:, 0]) for a in (hard, mixed))
    ):
        raise ValueError("unmatched DEV")
    rng = np.random.default_rng(CONFIG["seed"])
    rows = np.column_stack([hard[:, 0], mixed[:, 1] - hard[:, 1]])
    gains = []
    for _ in range(100):
        batch = rows[rng.integers(len(rows), size=(40, len(rows)))].sum(1)
        gains.extend(batch[:, 1] / batch[:, 0])
    lo, hi = np.quantile(gains, [0.025, 0.975]).tolist()
    p, h, m = [a.sum(0) for a in (parent, hard, mixed)]
    gain = float((m[1] - h[1]) / h[0])
    return dict(
        gain=gain, ci95=[lo, hi], advance=bool(gain >= 0.005 and lo > 0 and m[3] <= h[3] and m[1] >= p[1])
    )


def measure(root, receipt, pin, menu_file, out, extra=None):
    started = time.monotonic()
    rev = fit.source_revision()
    if rev["dirty"] or fit.BACKEND != "cython":
        raise ValueError("requires clean Cython")
    torch.set_num_threads(1)
    torch.manual_seed(CONFIG["seed"])
    done = pinned(root / "fit/DONE.json", PARENT)
    labels = pinned(receipt, pin)
    menu = pinned(menu_file, MENU)
    targets = labels["games"]
    train_ids = [(TRAIN, int(k)) for k in targets]
    dev = [(n, s) for n, s in done["roles"]["dev"] if n in DEV]
    if (
        labels["source"] != dict(head=PRODUCER, dirty=False)
        or labels["pilot"] != PILOT
        or labels["menu"] != MENU
        or labels["archive"] != menu["archive"]
        or labels["use"] != "training-only"
        or list(targets) != list(menu["games"])
        or len(train_ids) != 252
        or len(dev) != 1013
        or any(len(v) != menu["games"][k]["multi"] for k, v in targets.items())
        or not set(train_ids) <= set(map(tuple, done["roles"]["train"]))
        or len({s for _, s in train_ids + dev}) != len(train_ids) + len(dev)
    ):
        raise ValueError("wrong input or split")
    raw = (root / "fit/epoch-1.pt").read_bytes()
    if hashlib.sha256(raw).hexdigest() != done["epochs"][0]["sha256"]:
        raise ValueError("checkpoint drift")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    model = fit.JointModel(fit.board_layout(), width=saved["width"]).eval().requires_grad_(False)
    model.load_state_dict(saved["state_dict"])
    out.mkdir()
    with ExitStack() as stack:
        archives, pins = {}, {}
        for name in sorted(DEV | {TRAIN}):
            folder = root / "input" / name
            digest = pinned(folder / "DONE.json", done["inputs"][name])["archive_sha256"]
            path = folder / "games.zip"
            if fit.sha256(path) != digest or (name == TRAIN and digest != labels["archive"]):
                raise ValueError("changed archive")
            archives[name] = stack.enter_context(ZipFile(path))
            pins[path] = digest
        data = panel(model, archives, train_ids, targets)
        print("training", len(data[1]), flush=True)
        heads = dict(
            parent=model.policy, hard=train(model.policy, data, False), mixed=train(model.policy, data, True)
        )
        for name, (temp, weight) in (extra or {}).items():
            if name in heads:
                raise ValueError("reserved control")
            heads[name] = train(model.policy, data, True, temperature=temp, weight=weight)
        del data
        test = panel(model, archives, dev)
        if len(test[1]) != 105738:
            raise ValueError("wrong conditional DEV count")
        scores = {k: evaluate(v, test) for k, v in heads.items()}
    if fit.source_revision() != rev or any(fit.sha256(k) != v for k, v in pins.items()):
        raise ValueError("changed producer or archives")
    report = dict(
        source=rev,
        parent=PARENT,
        targets=pin,
        menu=MENU,
        config=CONFIG,
        train=train_ids,
        dev=dev,
        columns=["rows", "correct", "top3", "nll_sum"],
        scores={k: v.tolist() for k, v in scores.items()},
        backend=fit.BACKEND,
        torch=str(torch.__version__),
        elapsed_s=time.monotonic() - started,
    )
    return report, scores


def run(root, receipt, pin, menu_file, out):
    report, scores = measure(root, receipt, pin, menu_file, out)
    report = {**compare(**scores), **report}
    fit.publish(out / "DONE.json", lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(fit.sha256(out / "DONE.json"), report["advance"])


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), Path(sys.argv[5]))
