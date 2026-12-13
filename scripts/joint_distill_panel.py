"""Secondary matched diagnostic only. Does not modify the #308 or #351 gates."""

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from zipfile import ZipFile

import numpy as np
import torch

from scripts import joint_value_panel as ref
from scripts.joint_scale_value import fixed_batches

FIT = "323d2e3cdedef5f1f779dddae0e34fddc28aee00"
ARCHIVE = "3f5cf8d962527a93c65255a06fbfdbd7e932a4d5d548ac8848bca34861d1a534"
WIDTH = 128


def split(meta, fit, base):
    names = {f"greedy-{i}" for i in range(4)}
    entries = sorted((n, s) for n, s in meta["roles"]["dev"] if n in names)
    seeds = {s for _, s in entries}
    if (
        len(entries) != 401
        or len(seeds) != 401
        or set(map(str, seeds)) != set(base["games"])
        or any(meta["inputs"][n] != base["inputs"][n] for n in names)
        or len(fit["train"]) != 10000
        or len(fit["dev"]) != 1008
        or seeds.intersection(s for group in ("train", "dev") for _, s in fit[group])
    ):
        raise ValueError("mismatched or overlapping diagnostic games")
    return entries


def points(players, public):
    if np.any(players[:, 1:, 8:18]) or not np.array_equal(np.rint(players[:, 0, 6] * 10), public):
        raise ValueError("private opponent data or actor points mismatch")
    return np.asarray(public) + np.rint(players[:, 0, 17] * 5).astype(int)


def restore(model, path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("changed distilled checkpoint")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"]
    original = model.state_dict()
    if original.keys() != state.keys() or any(
        a.dtype != state[k].dtype
        or a.shape != state[k].shape
        or (not k.startswith("value.") and not torch.equal(a, state[k]))
        for k, a in original.items()
    ):
        raise ValueError("expected only value head changes")
    head = deepcopy(model.value)
    head.load_state_dict({k[6:]: v for k, v in state.items() if k.startswith("value.")})
    return head


@torch.no_grad()
def score(model, heads, data, rows):
    idx = [r["index"] for r in rows]
    graph = torch.from_numpy(data["graph"][idx])
    history = torch.as_tensor(data["history"][idx], dtype=torch.long)
    total = points(graph[:, ref.GLOBAL - 4 : ref.GLOBAL].numpy(), [r["points"] for r in rows])
    x = torch.cat(
        [model.encode(graph[i], history[i])[:n, ref.GLOBAL].contiguous() for i, n in fixed_batches(len(rows), WIDTH)]
    )
    probs = {k: h(x).softmax(-1)[:, 0].tolist() for k, h in heads.items()}
    return [dict(row, total=int(total[j]), **{k: p[j] for k, p in probs.items()}) for j, row in enumerate(rows)]


def run(root, reference, folder, pin, out):
    start = time.monotonic()
    ref.refuse_existing(out)
    rev = ref.source_revision()
    torch.set_num_threads(1)
    meta = ref.read(root / "fit/DONE.json", ref.PARENT)
    base = ref.read(reference, ref.CFG["end"])
    parent = ref.read(reference.with_name("parent.json"), ARCHIVE)
    errors = []
    fit = ref.read(folder / "DONE.json", pin)
    model, digest = ref.load("full", root / "fit", ref.PARENT)
    if (
        rev["dirty"]
        or ref.BACKEND != "cython"
        or fit["source"] != dict(head=FIT, dirty=False)
        or fit["backend"] != "cython"
        or fit["parent"] != ref.PARENT
        or fit["checkpoint"] != digest
        or fit["teacher_weight"] != 0.5
        or fit["encoder_batch"] != WIDTH
    ):
        raise ValueError("producer or fit mismatch")
    entries = split(meta, fit, base)
    heads = {k: restore(model, folder / f"{k}.pt", fit["checkpoints"][k]) for k in ("control", "mixed")}
    heads["parent"] = model.value
    games = {}
    for name in sorted({n for n, _ in entries}):
        shard = root / "input" / name
        archive = shard / "games.zip"
        expected = ref.read(shard / "DONE.json", meta["inputs"][name])["archive_sha256"]
        if ref.sha256(archive) != expected:
            raise ValueError("archive drift")
        with ZipFile(archive) as z:
            for n, s in entries:
                if n != name:
                    continue
                data = ref.unpack(z.read(str(s)))
                rows = ref.checked_rows(data, base["games"][str(s)])
                games[s] = score(model, heads, data, rows)
                for current, prior in zip(games[s], parent["games"][str(s)], strict=True):
                    if current["index"] != prior["index"]:
                        raise ValueError("parent alignment")
                    errors.append(abs(current["parent"] - prior["joint"]))

        if ref.sha256(archive) != expected:
            raise ValueError("archive changed during inference")
        print(name, len(games), flush=True)
    metrics = {}
    for arm in heads:
        panel = {s: [dict(r, joint=r[arm]) for r in rows] for s, rows in games.items()}
        metrics[arm] = dict(
            all=ref.summarize(panel, lambda r: True),
            masked=ref.summarize(panel, lambda r: r["masked"]),
            late=ref.summarize(panel, lambda r: r["total"] >= 7),
            nine=ref.summarize(panel, lambda r: r["total"] == 9),
        )
    overall = metrics["parent"]["all"]
    if (
        overall["n"] != 25476
        or not np.all(np.asarray(errors) <= 1e-6)
        or abs(overall["t12s"]["brier"] - base["summary"]["t12s_brier"]) > 1e-10
        or ref.source_revision() != rev
        or ref.sha256(folder / "DONE.json") != pin
    ):
        raise ValueError("baseline or source drift")
    report = dict(
        descriptive_only=True,
        parent_reference=ARCHIVE,
        max_parent_error=max(errors),
        revision=rev,
        backend=ref.BACKEND,
        fit=pin,
        reference=ref.CFG["end"],
        parent=ref.PARENT,
        metrics=metrics,
        games=games,
        elapsed_s=time.monotonic() - start,
        bootstrap={k: ref.PLAN[k] for k in ("seed", "alpha", "draws")},
        batch=WIDTH,
    )
    ref.publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))
    print(ref.sha256(out))


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], Path(sys.argv[5]))
