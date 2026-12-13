"""Test label-only lineup correction. See #172 comment 7672316025. Reused DEV only."""

from copy import deepcopy
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts import joint_mixed_cache as cache

f, t, cal = cache.f, cache.t, cache.cal
CACHE_HEAD = "1752b322531cf18b6990d24c6c09dbc0b81e6c2e"
DIAG = "e3d1861df9d15a9a9a8ce1128aeb7181f53d3281e78432f093d5057599bcd292"
GATE = dict(min_hybrid_gain=0.0005, draws=4000, seed=172391, use="independent replication only")


def corrected(data, beta):
    q, h, y = data["q"], data["hybrid"], data["y"]
    if q.shape != y.shape or h.shape != q.shape or not np.isin(h, [0, 1]).all() or (q < 0).any():
        raise ValueError("invalid teacher labels")
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(0.75 * y + 0.25 * q.astype(np.float32), data["soft"])
    return 0.75 * y + 0.25 * cal.adjust(q, h, beta).astype(np.float32)


def train(folder, pins, beta, primary, parent, outcome):
    games = []
    arrays = []
    for _, counts, data in cache.blocks(folder, pins, "train"):
        games.extend(counts.tolist())
        arrays.append((data["x"], data["y"], corrected(data, beta)))
    if games != primary["training"]:
        raise ValueError("changed training games")
    x, y, q = (torch.from_numpy(np.concatenate(a)) for a in zip(*arrays, strict=True))
    if len(x) != 403960:
        raise ValueError("missing handoffs")
    # Only x enters either head. Identical order, optimizer and initialization to #393.
    control, student = f.train(parent, x, y, q)
    for k, v in control.state_dict().items():
        torch.testing.assert_close(v, outcome.state_dict()[k], atol=0, rtol=0)
    return student


def report(panels, baseline):
    # #393's parent slot is the original uncorrected student in this comparison.
    if set(panels) != set(baseline):
        raise ValueError("panel coverage")
    result = {}
    for k, values in panels.items():
        ref = baseline[k]
        if (values["boards"], values["ends"]) != (ref["boards"], ref["ends"]):
            raise ValueError("changed DEV")
        scores = dict(values["metrics"])
        scores["uncorrected"] = scores.pop("parent")
        scores["corrected"] = scores.pop("distilled")
        for a, b in [("uncorrected", "distilled"), ("outcome", "outcome"), ("t12s", "t12s")]:
            cache.parity(scores[a], ref["metrics"][b])
        gain = {name.replace("parent_", "uncorrected_"): stat for name, stat in values["distilled_gain"].items()}
        result[k] = dict(boards=values["boards"], ends=values["ends"], metrics=scores, corrected_gain=gain)
    return result


def decision(result):
    h = result["driver_H"]["corrected_gain"]
    all_rows = result["all"]["corrected_gain"]
    return dict(
        replicate=bool(
            h["outcome_brier"]["delta"] >= GATE["min_hybrid_gain"]
            and min(h[k + "_brier"]["ci95"][0] for k in ("outcome", "uncorrected")) > 0
            and min(all_rows["outcome_" + m]["delta"] for m in ("brier", "nll")) >= 0
        ),
        hybrid_over_t12s=bool(h["t12s_brier"]["ci95"][0] > 0),
    )


def validate(done):
    expected = dict(
        source=dict(head=CACHE_HEAD, dirty=False),
        primary=cache.PRIMARY,
        full=f.FULL_MODEL,
        capture=cal.CAPTURE,
        labels=cal.LABELS,
        backend="cython",
        threads=1,
        precision=t.PRECISION,
        parity_atol=1e-10,
        train_head_atol=0,
    )
    if any(done[k] != v for k, v in expected.items()) or not 0 <= done["max_t12s_error"] <= f.ref.TOL:
        raise ValueError("wrong cache")
    if set(done["shards"]) != {f"shard-{i:02d}" for i in range(32)}:
        raise ValueError("partial cache")


def run(full, original, diag, folder, digest, out):
    start = time.monotonic()
    f.runtime()
    source = t.source_revision()
    if source["dirty"] or not source["head"]:
        raise ValueError("clean producer required")
    correction = t.pinned(diag / "DONE.json", DIAG)
    if not correction["report"]["justify_student_test"] or correction["labels"] != cal.LABELS:
        raise ValueError("diagnostic did not pass")
    beta = correction["params"][2]
    done = t.pinned(folder / "DONE.json", digest)
    validate(done)
    pins = done["shards"]
    primary = t.pinned(original / "DONE.json", cache.PRIMARY)
    if primary["config"] != f.CONFIG or (f.panel.SEED, f.panel.DRAWS) != (GATE["seed"], GATE["draws"]):
        raise ValueError("changed comparison")
    model = f.parent(full)
    heads = {}
    for k, sha in primary["checkpoints"].items():
        clone = deepcopy(model)
        clone.load_state_dict(f.load(original / (k + ".pt"), sha)["state_dict"])
        heads[k] = clone.value
    out.mkdir()
    student = train(folder, pins, beta, primary, model.value, heads["outcome"])
    saved = f.load(f.checkpoint(full), f.FULL_MODEL)
    for key, v in student.state_dict().items():
        saved["state_dict"]["value." + key] = v
    path = out / "corrected.pt"
    f.publish(path, lambda p: torch.save(saved, p))
    sha = t.sha256(path)
    restored = deepcopy(model)
    restored.load_state_dict(f.load(path, sha)["state_dict"])
    candidates = dict(parent=heads["distilled"], outcome=heads["outcome"], distilled=restored.value)
    results = report(cache.evaluate(folder, pins, candidates), primary["report"]["panels"])
    if t.sha256(folder / "DONE.json") != digest or t.sha256(path) != sha or source != t.source_revision():
        raise ValueError("inputs changed")
    t.write(
        out / "DONE.json",
        dict(
            source=source,
            primary=cache.PRIMARY,
            diagnostic=DIAG,
            cache=digest,
            checkpoint=sha,
            config=f.CONFIG,
            gate=GATE,
            params=beta,
            panels=results,
            decision=decision(results),
            seconds=time.monotonic() - start,
            backend=t.BACKEND,
            workers=1,
            threads=1,
        ),
    )
    print(t.sha256(out / "DONE.json"))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:5]), sys.argv[5], Path(sys.argv[6]))
