import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_selective_transfer as t  # noqa: E402


def test_select(monkeypatch):
    rows = [
        ("greedy-120" if k == "greedy" else k + "-0", 20 * i + 19)
        for i, k in enumerate(x for x in t.SOURCES for _ in range(64))
    ]
    cfg = {key: {n: 1 for n, _ in rows} for key in ("shard_revisions", "seed_sha256", "source_sha256", "seal_sha256")}
    meta = dict(roles=dict(dev=[("greedy-4", 0)] + rows[::-1], train=[]), config=cfg)
    receipt = dict(roles=dict(train=[], dev=[]))
    monkeypatch.setattr(t, "PANEL", hashlib.sha256(json.dumps(rows).encode()).hexdigest())
    groups, _ = t.select(meta, receipt)
    assert sum(groups.values(), []) == rows
    for role in [receipt["roles"]["train"], receipt["roles"]["dev"], meta["roles"]["train"]]:
        role.append(("other", 19))
        with pytest.raises(ValueError):
            t.select(meta, receipt)
        role.clear()
    meta["roles"]["dev"].pop()
    with pytest.raises(ValueError):
        t.select(meta, receipt)


def test_normalize_private_boundary():
    g = np.zeros((3, t.ref.GLOBAL + 1, 35))
    g[1, t.ref.GLOBAL, 11] = 1
    g[1, t.ref.GLOBAL - 4, 10] = 0.3
    a, n = t.canonical(g, [0, 1])
    assert n == 1 and g[1, t.ref.GLOBAL, 11] == 1 and a[1, t.ref.GLOBAL, 11] == 0
    assert a[1, t.ref.GLOBAL - 4, 10] == 0.3
    for k in (1, 2, 3):
        g[1, t.ref.GLOBAL - k, 17] = 1
        with pytest.raises(ValueError):
            t.canonical(g, [1])
        g[1, t.ref.GLOBAL - k, 17] = 0
    g[1, t.ref.GLOBAL, 11] = 0.5
    with pytest.raises(ValueError):
        t.canonical(g, [1])


def test_flags_only_predeclared_metrics():
    m = dict(metrics=t.audit.METRICS, lower=[[0.1, 0.1, 0, 0.001], [0, 0, 0.1, 0.1]])
    assert t.flags(m) == ["actor_brier"]
    m["lower"][0] = [0, 0, 0.001, -0.001]
    assert t.flags(m) == ["opponent_contribution"]
