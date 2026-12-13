from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_nine_blend as b  # noqa: E402


def test_known_calibration():
    x = np.repeat([-1.0, 1.0], 10)
    y = np.array([True] * 2 + [False] * 8 + [True] * 6 + [False] * 4)
    beta = b.platt(x, y)
    assert np.allclose(1 / (1 + np.exp(-(beta[0] + beta[1] * np.array([-1, 1])))), [0.2, 0.6])
    with pytest.raises(ValueError, match="slope"):
        b.platt(-x, y)
    with pytest.raises(ValueError, match="invalid"):
        b.platt(x, np.ones(20, dtype=bool))


def test_blend_and_calibration_order():
    entries = [("a", 1), ("a", 2)]
    games = {entries[0]: [[0, 1, 2, 0, 8, True, True, 0.4]], entries[1]: [[2, 0, 4, 1, 8, False, True, 0.3]]}
    data = dict(
        y=np.array([True, False]),
        counts=np.array([1, 1]),
        public=np.array([8, 8]),
        masked=np.array([True, False]),
        scores=np.array([[7.0, 4.0], [0.0, 0.0]]),
    )
    raw, _ = b.logits(games, entries, data)
    np.testing.assert_allclose(1 / (1 + np.exp(-raw)), [[0.4, 0.3], [0.45, 0.4]])
    result = b.compare(raw, data, np.array([[0.0, 1.0], [1.0, 0.5]]))
    assert result["primary"]["predicted"][0] == pytest.approx(0.35)
    assert result["primary"]["predicted"][1] == pytest.approx(np.mean(1 / (1 + np.exp(-1 - 0.5 * raw[1]))))
    assert "advance" not in result["descriptive"] and not result["primary"]["advance"]
    with pytest.raises(ValueError, match="invalid"):
        b.compare(raw, data, np.array([[0.0, 1.0], [1.0, -0.5]]))


def test_reject_reused_calibration_game(monkeypatch):
    entries = [("greedy-80", i) for i in range(4029)]
    import hashlib
    import json

    monkeypatch.setattr(b, "PANEL", hashlib.sha256(json.dumps(entries).encode()).hexdigest())
    meta = dict(roles=dict(train=[], dev=entries))
    with pytest.raises(ValueError, match="overlapping"):
        b.select(meta, dict(roles=dict(train=[], dev=[])), [("greedy-140", 100)])
