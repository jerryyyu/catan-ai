"""Exploratory fresh lineup attribution after #393. Never advances a model."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_lineup_fit as lineup, joint_lineup_panel as panel
from scripts.artifact_guard import publish

fit = lineup.fit
t = fit.t
PRIMARY = "9c9f898f13e2ba51ee4a622b021d7e9b3c50432f"


def validate(primary, capture, label_pin):
    if (
        primary["source"] != dict(head=PRIMARY, dirty=False)
        or primary["parent"] != fit.FULL_MODEL
        or primary["full"] != fit.pilot.FULL
        or primary["control"] != fit.CONTROL
        or primary["labels"] != label_pin
        or primary["config"] != fit.CONFIG
        or primary["backend"] != "cython"
        or primary["reference"] != fit.REFERENCE
        or primary["report"]["capture"] != capture
        or primary["report"]["games"] != 2048
        or primary["report"]["panels"]["all"]["boards"] != 512
    ):
        raise ValueError("unmatched primary receipt")
    lineup.ranges(primary["training"], primary["rows"])


def save_heads(layer, pairs, out):
    pins = {}
    restored = {}
    for arm, pair in pairs.items():
        for target, head in pair.items():
            name = f"{arm}_{target}"
            path = out / f"{name}.pt"
            publish(path, lambda p, h=head: torch.save(h.state_dict(), p))
            pins[name] = t.sha256(path)
            saved = fit.load(path, pins[name])
            loaded = deepcopy(layer).eval().requires_grad_(False)
            loaded.load_state_dict(saved, strict=True)
            for k, v in head.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[k], v, atol=0, rtol=0)
            restored[name] = loaded
    if set(restored) != set(panel.ARMS):
        raise ValueError("incomplete heads")
    return pins, restored


def run(full, folder, capture, labels, label_pin, receipt, primary_path, primary_pin, out, workers):
    start = time.monotonic()
    rev = t.source_revision()
    fit.runtime()
    if rev["dirty"] or not rev["head"] or not 1 <= workers <= 6:
        raise ValueError("source or worker count")
    primary = t.pinned(primary_path, primary_pin)
    validate(primary, capture, label_pin)
    selected = lineup.selection()
    model = fit.parent(full)
    out.mkdir(mode=0o700)
    args = (folder, labels, capture, label_pin, fit.CONTROL, receipt)
    games = []
    blocks = []
    # Replay exactly the #393 batch boundaries. Its receipt stores counts, not encoder outputs.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for counts, data in pool.map(fit.encode, [(full, args, i) for i in range(32)]):
            if counts != primary["training"][len(games) : len(games) + len(counts)] or any(
                len(a) != sum(n for _, _, n in counts) for a in data
            ):
                raise ValueError("changed TRAIN stream")
            games.extend(counts)
            blocks.append(data)
            print("encoded", len(games), time.monotonic() - start, flush=True)
    if games != primary["training"]:
        raise ValueError("missing TRAIN games")
    tensors = [torch.from_numpy(np.concatenate(v)) for v in zip(*blocks, strict=True)]
    del blocks
    pairs = lineup.train(model.value, games, *tensors)
    pins, heads = save_heads(model.value, pairs, out)

    @torch.inference_mode()
    def predict(steps):
        x = fit.student.frozen_features(model, *fit.student.inputs(steps))
        return {name: head(x).softmax(-1).numpy() for name, head in heads.items()}

    report = panel.evaluate(folder, capture, fit.CONTROL, receipt, predict)
    if report["all"]["ends"] != primary["report"]["panels"]["all"]["ends"]:
        raise ValueError("changed DEV coverage")
    if (
        t.source_revision() != rev
        or t.sha256(fit.checkpoint(full)) != fit.FULL_MODEL
        or t.sha256(primary_path) != primary_pin
        or t.sha256(labels / "DONE.json") != label_pin
        or t.sha256(receipt) != t.REPLAY
        or t.sha256(folder / "DONE.json") != capture
        or any(t.sha256(out / f"{k}.pt") != v for k, v in pins.items())
    ):
        raise ValueError("changed inputs")
    config = {k: v for k, v in fit.CONFIG.items() if k != "batch"}
    config.update(boards_per_step=lineup.BOARDS_PER_STEP, optimizer="AdamW", weighting="mean per board")
    training = {a: [row for row in games if row[0] in seeds] for a, seeds in selected.items()}
    t.write(
        out / "DONE.json",
        dict(
            use="exploratory only, reused #393 DEV",
            source=rev,
            primary=primary_pin,
            parent=fit.FULL_MODEL,
            full=fit.pilot.FULL,
            control=fit.CONTROL,
            capture=capture,
            labels=label_pin,
            replay=t.REPLAY,
            training=training,
            selection=lineup.PINS,
            head_state_dicts=pins,
            config=config,
            report=report,
            backend=t.BACKEND,
            torch=str(torch.__version__),
            workers=workers,
            threads=1,
            seconds=time.monotonic() - start,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        sys.argv[3],
        Path(sys.argv[4]),
        sys.argv[5],
        Path(sys.argv[6]),
        Path(sys.argv[7]),
        sys.argv[8],
        Path(sys.argv[9]),
        int(sys.argv[10]),
    )
