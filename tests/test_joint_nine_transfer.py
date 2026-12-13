import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_nine_transfer as t  # noqa: E402


def test_own_vp_only():
    g = np.zeros((3, 150, 35))
    own = g[:, t.ref.GLOBAL - 4]
    own[:, 6] = [0.7, 0.8, 0.9]
    own[:, 17] = [0.2, 0.2, 0.0]
    keep, public = t.eligible(g)
    assert list(keep) == [False, True, True] and list(public) == [7, 8, 9]
    for player, channel in [(t.ref.GLOBAL - 2, 17), (t.ref.GLOBAL, 11)]:
        bad = g.copy()
        bad[0, player, channel] = 1.0
        with pytest.raises(ValueError):
            t.eligible(bad)


def test_pair_weights_ties_and_unopposed():
    y = np.array([1, 0, 0, 0, 1, 0, 1], dtype=bool)
    level = np.array([6, 6, 6, 6, 7, 7, 8])
    score = np.array([2, 1, 2, 0, 1, 4, 9])
    assert t.auc(y, level, score) == 2.5 / 4
    with pytest.raises(ValueError):
        t.auc(y, np.arange(7), score)


def test_gates_and_empty_games():
    y = np.tile([True, False], 1000)
    scores = np.stack([np.zeros(len(y)), np.where(y, 1.0, -1.0)])
    public = np.full(len(y), 8)
    counts = [2] * 1000 + [0] * 100
    r = t.summarize(y, public, scores, counts)
    assert r["advance"] and r["games"] == 1000 and r["lower"] == pytest.approx(r["gain"])
    assert not t.summarize(y, public, scores, [4] * 500)["advance"]
    assert not t.summarize(y, public, np.stack([scores[1] * 0.1, scores[1]]), counts)["advance"]
    with pytest.raises(ValueError):
        t.summarize(y, public, scores, counts[1:])


def test_split_rejects_overlapping_games(monkeypatch):
    entries = [("greedy-140", i * 20 + 19) for i in range(4036)]
    monkeypatch.setattr(t, "PANEL", hashlib.sha256(json.dumps(entries).encode()).hexdigest())
    meta = dict(roles=dict(train=[], dev=entries))
    for role in ["train", "dev"]:
        receipt = dict(roles=dict(train=[], dev=[]))
        receipt["roles"][role] = [("other", 19)]
        with pytest.raises(ValueError, match="overlap"):
            t.select(meta, receipt)
