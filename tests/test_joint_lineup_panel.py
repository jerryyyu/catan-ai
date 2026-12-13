from pathlib import Path
import sys
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import joint_lineup_panel as m  # noqa: E402


def test_relative(monkeypatch):
    steps = [dict(actor=3), dict(actor=0)]
    monkeypatch.setattr(m.pilot.t, "command", lambda *args: dict(ends=steps))
    meta = dict(role="dev", seed=1, rotation=0, pattern="GGGG", ends=2)
    record = dict(game=dict(winner_position=0), ends=[[3, 3], [8, 0]])
    scores = {k: [[0.25] * 4] * 2 for k in m.ARMS}
    scores["mixed_distilled"] = [[0, 1, 0, 0], [1, 0, 0, 0]]

    def predict(x):
        assert x == steps
        return scores

    row = m.observe(record, meta, predict)
    np.testing.assert_allclose(row, [2] + [0.625] * 3 + [0] + [2 * np.log(4)] * 3 + [0])
    with pytest.raises(ValueError, match="TRAIN"):
        m.observe(record, dict(meta, role="train"), predict)
    scores["pure_outcome"] = [[0.5] * 4] * 2
    with pytest.raises(ValueError, match="prediction"):
        m.observe(record, meta, predict)


def test_strata_and_sign():
    row = np.array([1, 1, 1, 1, 0, 2, 2, 2, 0])
    other = np.array([1] + [0] * 8)
    s = m.summary({("GGGG", 1): row * 4, ("HGGG", 2): other * 12})
    for k, v in [("actor_brier", 0.25), ("four_seat_nll", 0.5)]:
        gains = s[k]["gains"]
        for name in m.CONTRASTS:
            assert gains[name]["ci95"] == ([0, 0] if name in ("mixed_gain_outcome", "teacher_gain_pure") else [v, v])
    s = m.summary({("GGGG", 1): row * 4, ("GGGG", 2): other * 12})
    assert s["actor_brier"]["gains"]["mixed_gain_distilled"]["ci95"] == [0, 1]


def test_schedule(tmp_path, monkeypatch):
    monkeypatch.setattr(m.pilot, "archive", lambda *a: ({f"shard-{i:02d}": i for i in range(32)}, None))
    monkeypatch.setattr(
        m.pilot, "manifest", lambda path, i, d: {k: dict(v, sha256=k) for k, v in m.pilot.expected(i).items()}
    )
    monkeypatch.setattr(m.pilot.t, "sha256", lambda f: "pin")
    monkeypatch.setattr(m.pilot.t, "pinned", lambda f, d: d)

    def obs(record, meta, predict):
        assert meta["role"] == "dev" and record == meta["sha256"]
        return np.ones(9)

    monkeypatch.setattr(m, "observe", obs)
    result = m.evaluate(tmp_path, "pin", None, None, None)
    assert result["games"] == result["all"]["ends"] == 2048
    assert result["by_lineup"]["HGGG"]["boards"] == 256
    assert len(result["board_totals"]) == 512
    assert all(b["totals"][0] == 4 for b in result["board_totals"].values())
