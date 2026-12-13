"""Compare matched pilots on the reused TRAIN stop panel. No selection or gameplay gate."""

from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import torch

from scripts import joint_stop_replay as replay
from scripts.joint_plan_metrics import paired_metrics

s = replay.s
fit = s.fit
CACHE = "e66f56abe5320180d62e1d30c60aa73b80e234db"
BASE = "d330a59f0c0e7e57798eddcf572886773bd032ff"
CPU = "a33fb3b8853b6041ae2adc589d042a0d7e3a34c3"
RATE = "7c2fc4ccaa4516a55f40283e2d204e470d1e6f81"
ORDER_RATE = "0b807cd1c06c9d2bf733c3ae07a69ca1ab0d8c19"
UNIFORM = "b03f8cee4cd1577730abb8138f3acaf31958bd0b"
INPUT_RATE = "2d66ed925826f3d6b24908cf2495f41b1b33ebec"
PRODUCERS = dict(
    slow_input=INPUT_RATE,
    uniform_placement=UNIFORM,
    slow_encoder=RATE,
    cpu_shuffle=ORDER_RATE,
    slow_shuffle=ORDER_RATE,
    control=BASE,
    shuffle=BASE,
    light=BASE,
    placement="3549fdb9aa9fba7718e37130683c3ad8525032db",
    aux_control=CPU,
    no_aux=CPU,
    no_placement=CPU,
    no_belief=CPU,
    handoff="50afa2343a3bf38b77fe3f82d6fe99fbf7426e60",
)
PREFIX = "7a255e591f49ab70b2e1a60f22cb4532bfeb54c6f3cd55771d9177ce3ca93972"
MIXED = "bd0ab69c549f3623bdc246530aa39c1d2177ef86d579a691a64d95a1c606b9fe"
CONFIG = "9b811778c2bef3d9f1e8781d9bd679917eddf4880aa76708924e4743fd93940a"


def pilot(arm, folder, pin, parent):
    receipt = json.loads(fit.checked(folder / "DONE.json", pin))
    raw = fit.checked(folder / "snapshot.pt", receipt.pop("checkpoint"))
    receipt.pop("elapsed")
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    head = PRODUCERS[arm]
    config = receipt["config"]
    if hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest() != CONFIG:
        raise ValueError("changed config")
    weights = config["weights"].copy()
    if arm in ("placement", "light"):
        weights["placement_value"] = 0.05
    if arm == "light":
        weights["value"] = 0.1
    if arm in ("no_placement", "no_aux"):
        weights["placement_value"] = 0
    if arm in ("no_belief", "no_aux"):
        weights["belief"] = 0
    shuffled = arm in ("shuffle", "cpu_shuffle", "slow_shuffle")
    expected = dict(
        arm=arm,
        revision=dict(head=head, dirty=False),
        parent=json.loads(fit.full.SPEC.read_bytes())["fit"]["receipt"],
        weights=weights,
        config=config,
        backend="cython",
        device="cpu" if head in (CPU, RATE, ORDER_RATE, UNIFORM, INPUT_RATE) or arm == "handoff" else "mps",
        rows=12800000,
        steps=100000,
        threads=1,
        window=4096 if shuffled else 64,
        prefix_sha256=PREFIX,
        order_sha256=MIXED if shuffled else PREFIX,
    )
    if arm in ("slow_encoder", "slow_shuffle"):
        expected.update(
            encoder_lr=2e-6,
            readout_lr=2e-5,
            encoder_modules=["project", "kind", "node_position", "local", "history", "history_position", "global_attention"],
        )
    if head in (RATE, ORDER_RATE):
        expected["declaration"] = 7675165713 if head == RATE else 7676549864
    if head == INPUT_RATE:
        expected.update(declaration=7677630992, input_lr=2e-6, other_lr=2e-5, input_modules=["project", "kind"])
    if head == UNIFORM:
        expected.update(declaration=7677401724, placement_targets=262558, placement_batches=93012)
    if head == CPU:
        expected.update(declaration=7673108786, frozen=[k for k, v in weights.items() if not v])
    if arm == "handoff":
        n, m = receipt["handoffs"], receipt["masked_handoffs"]
        if not 0 < m < n <= expected["rows"]:
            raise ValueError("invalid handoffs")
        expected.update(declaration=7673439491, handoffs=n, masked_handoffs=m, value_scope="pre_end_turn")
    if receipt != expected or saved["audit"] != expected:
        raise ValueError("pilot identity")
    model = deepcopy(parent)
    model.load_state_dict(saved["state_dict"], strict=True)
    for k, t in model.state_dict().items():
        if not torch.isfinite(t).all():
            raise ValueError("invalid weights")
        if k.split(".")[0] in expected.get("frozen", []) and not torch.equal(t, parent.state_dict()[k]):
            raise ValueError("changed disabled head")
    return model.eval()


def blocks(cache, pin, games):
    done = json.loads(fit.checked(cache / "DONE.json", pin))
    files = done["files"]
    start = json.loads(fit.checked(cache / "start.json", files["start.json"]))
    if (
        done["source"] != dict(head=CACHE, dirty=False)
        or done["reference"] != replay.SEAL
        or done["backend"] != "cython"
        or done["precision"] != s.c.base.PRECISION
        or done["pins"] != s.PINS
        or done["design"] != s.CFG
        or done["pairs"] != 1792
        or done["boards"] != s.COUNT
        or any(done[k] != v for k, v in start.items())
        or len(files) != 17
    ):
        raise ValueError("replay identity")
    for first in range(s.FIRST, s.FIRST + s.COUNT, 32):
        name = f"{first}.pt"
        payload = torch.load(io.BytesIO(fit.checked(cache / name, files[name])), map_location="cpu", weights_only=True)
        if list(payload) != list(range(first, first + 32)):
            raise ValueError("seed alignment")
        batch = []
        for seed, items in payload.items():
            game = games[seed]
            arrays = []
            for row, (x, h, w, v) in zip(game["rows"], items, strict=True):
                validate(x, h, w, v, row["turn"])
                arrays.append((x.numpy(), h.numpy(), w.numpy(), v.numpy()))
            # Labels are retained only on the reporting side. score_batch ignores its final tensor.
            batch.append((game, arrays))
        yield batch


def validate(x, h, w, v, turn):
    n = len(x)
    if (
        not 1 <= n <= 10
        or x.shape != (n, fit.GLOBAL + 1, fit.FEATURES)
        or h.shape != (n, fit.HISTORY)
        or h.dtype != torch.long
        or (h < 0).any()
        or (h >= fit.VOCAB).any()
        or x[:, fit.GLOBAL, 11].any()
        or x[:, fit.GLOBAL - 3 : fit.GLOBAL, 8:18].any()
        or not torch.allclose(x[:, fit.GLOBAL, 9], x.new_full((n,), turn / 100))
        or any(t.dtype != torch.float32 or not t.isfinite().all() for t in (x, w, v))
        or w.shape != (2, n)
        or v.shape != (2,)
        or (w.gt(0).sum(0) != 1).any()
    ):
        raise ValueError("invalid cached pair")
    fit.paired_loss(torch.zeros(n, 4), w, v, torch.zeros(2))


def score(model, batch):
    # Never let score_batch mutate the sealed reference rows or see continuation results.
    redacted = [
        (
            dict(seed=g["seed"], rows=[dict(kind=r["kind"]) for r in g["rows"]]),
            [(*item, torch.zeros(2).numpy()) for item in arrays],
        )
        for g, arrays in batch
    ]
    return s.score_batch(model, redacted)


def report(rows, arm, baseline):
    result = s.summary([dict(seed=r["seed"], labels=r["labels"], t12s=r[baseline], outcome=r[arm]) for r in rows])
    if rows:
        result["baseline"] = result.pop("t12s")
        result["pilot"] = result.pop("outcome")
    if "win_delta" in result:
        result["plan_metrics"] = paired_metrics(
            [r["seed"] - s.FIRST for r in rows],
            [r["labels"] for r in rows],
            [r[arm] for r in rows],
            [r[baseline] for r in rows],
            boards=s.COUNT,
            draws=s.CFG["draws"],
            seed=s.CFG["bootstrap_seed"],
        )
        choice = result["plan_metrics"]["choice_win"]
        if choice["delta"] != result["win_delta"]["mean"] or choice["delta_ci95"] != result["win_delta"]["ci95"]:
            raise ValueError("inconsistent paired choice statistics")
    return result


def baselines():
    # The panel's student() replaces the cached Full500 readout in place.
    # Build both critics from an independently verified, uncached parent.
    parent = fit.full.field.load.__wrapped__("runs/u500", fit.full.SPEC).eval().requires_grad_(False)
    original = deepcopy(parent)
    raw = fit.checked(Path("runs/outcome.pt"), s.CFG["outcome"])
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")["state_dict"]
    original.load_state_dict(state, strict=True)
    if {k for k, v in parent.state_dict().items() if not torch.equal(v, state[k])} != {"value.weight", "value.bias"}:
        raise ValueError("encoder mismatch")
    return parent, original


def run(reference, cache, cache_pin, arm, folder, pin, out):
    started = time.monotonic()
    manifest = s.manifest(1)
    _, games = replay.reference(reference)
    parent, original = baselines()
    models = {"parent": parent, arm: pilot(arm, folder, pin, parent)}
    rows = []
    for batch in blocks(cache, cache_pin, games):
        expected = [row for g, _ in batch for row in g["rows"]]
        replay.check_scores(expected, score(original, batch))
        current = [{k: r[k] for k in ("seed", "seat", "step", "kind", "labels", "t12s", "outcome")} for r in expected]
        for name, model in models.items():
            for r, p in zip(current, score(model, batch), strict=True):
                r[name] = p["outcome"]
        rows.extend(current)
    if len(rows) != 1792 or s.manifest(1) != manifest:
        raise ValueError("coverage or runtime")
    results = {}
    for name in ("all", "road", "trade_build"):
        selected = [r for r in rows if name == "all" or r["kind"] == name]
        results[name] = {base: report(selected, arm, base) for base in ("t12s", "parent", "outcome")}
    s.c.publish(
        out,
        lambda tmp: tmp.write_text(
            json.dumps(
                dict(
                    runtime=manifest,
                    reference=replay.SEAL,
                    cache=cache_pin,
                    arm=arm,
                    pilot=pin,
                    rows=rows,
                    results=results,
                    seconds=time.monotonic() - started,
                    interpretation="Deltas are pilot minus named baseline. Advantage is stop minus continue. Unadjusted intervals, reused TRAIN only.",
                ),
                allow_nan=False,
            )
        ),
    )


if __name__ == "__main__":
    ref, cache, cache_pin, arm, folder, pin, out = sys.argv[1:]
    run(Path(ref), Path(cache), cache_pin, arm, Path(folder), pin, Path(out))
