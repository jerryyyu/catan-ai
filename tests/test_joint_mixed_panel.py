import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import joint_mixed_panel as m  # noqa: E402


def test_scores(monkeypatch):
    monkeypatch.setattr(m.pilot.t, "command", lambda *args: dict(ends=[dict(actor=3), dict(actor=0)]))
    meta = dict(role="dev", seed=1, rotation=3, pattern="HGGG", ends=2)
    record = dict(game=dict(winner_position=0), ends=[[1, 3], [4, 0]])

    def predict(steps):
        assert steps == [{"actor": 3}, {"actor": 0}]
        return dict(
            parent=[[0.25] * 4] * 2, outcome=[[0.25] * 4] * 2, distilled=[[0, 1, 0, 0], [1, 0, 0, 0]], t12s=[0.5, 0.5]
        )

    q, l, y, d = m.observations(record, meta, predict)
    assert d.tolist() == ["H", "G"] and y.tolist() == [False, True]
    row = m.totals(q, l, y)
    panel = m.summary({("HGGG", 1): row * 4})
    assert panel["boards"] == 1 and panel["ends"] == 8
    assert panel["distilled_gain"]["t12s_brier"]["ci95"] == [0.25, 0.25]
    assert panel["distilled_gain"]["outcome_nll"]["delta"] == pytest.approx(np.log(4))
    assert panel["metrics"]["parent"]["actor_ece"] == 0.25
    assert panel["metrics"]["distilled"]["bin_counts"] == [4] + [0] * 8 + [4]
    assert "four_seat_nll" not in panel["metrics"]["t12s"]
    with pytest.raises(ValueError, match="TRAIN"):
        m.observations(record, dict(meta, role="train"), predict)
    for bad in (dict(t12s=[0.2]), dict(parent=[[0.5] * 4] * 2), dict(distilled=[[np.nan] * 4] * 2)):
        with pytest.raises(ValueError, match="invalid"):
            m.observations(record, meta, lambda steps, bad=bad: dict(predict(steps), **bad))


def test_stratified():
    def row(p):
        return m.totals(np.array([[p, p, 0, p]]), np.zeros((1, 3)), np.array([False]))

    # Distinct strata keep their original multiplicity, including unequal row counts.
    boards = {("HGGG", 1): 4 * row(1.0), ("GGGG", 2): 12 * row(0.0)}
    assert m.summary(boards)["distilled_gain"]["parent_brier"]["ci95"] == [0.25, 0.25]
    same = {("HGGG", 1): 4 * row(1.0), ("HGGG", 2): 12 * row(0.0)}
    assert m.summary(same)["distilled_gain"]["parent_brier"]["ci95"] == [0.0, 1.0]


def test_complete_schedule(tmp_path, monkeypatch):
    shards = {f"shard-{i:02d}": str(i) for i in range(32)}
    monkeypatch.setattr(m.pilot, "archive", lambda *args: (shards, None))
    monkeypatch.setattr(
        m.pilot, "manifest", lambda f, i, d: {k: dict(v, sha256=k) for k, v in m.pilot.expected(i).items()}
    )
    monkeypatch.setattr(m.pilot.t, "sha256", lambda f: "pin")
    monkeypatch.setattr(m.pilot.t, "pinned", lambda f, d: d)

    def obs(name, meta, predict):
        assert meta["role"] == "dev" and name == meta["sha256"]
        return (
            np.ones((4, 4)) * 0.25,
            np.ones((4, 3)),
            np.array([True, False, False, False]),
            np.array(list(meta["pattern"])),
        )

    monkeypatch.setattr(m, "observations", obs)
    report = m.evaluate(tmp_path, "pin", None, None, None)
    panels = report["panels"]
    assert report["games"] == 2048 and panels["all"]["boards"] == 512
    assert panels["lineup_HGGG"]["boards"] == 256
    assert panels["driver_H"]["ends"] + panels["driver_G"]["ends"] == 8192
    assert panels["driver_H"]["boards"] == 448
