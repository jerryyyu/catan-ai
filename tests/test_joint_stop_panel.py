# ruff: noqa: E402
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("torch")
from scripts import joint_stop_panel as s


def test_selection():
    def kind(*types):
        return s.category([{"type": t} for t in types])

    assert kind("build_road") == "road"
    assert kind("bank_trade", "bank_trade", "build_city") == "trade_build"
    assert kind("bank_trade", "build_settlement") == "trade_build"
    assert kind("build_road", "bank_trade") is None
    assert kind("bank_trade", "buy_development") is None
    assert kind() is None


def test_stop_difference():
    rows = [dict(seed=s.FIRST + i, t12s=[0.2, 0.2], outcome=[0.1, 0.2], labels=[1, 0]) for i in range(128)]
    result = s.summary(rows)
    assert result["t12s"] == dict(stops=0, ties=128)
    assert result["stop_delta"]["ci95"] == [1, 1]
    assert result["win_delta"]["ci95"] == [-1, -1]
    assert "stop_delta" not in s.summary(rows[:32] * 4)
    assert "stop_delta" not in s.summary(rows[:127])
    rows[0]["outcome"][0] = float("nan")
    with pytest.raises(ValueError, match="scores"):
        s.summary(rows)


def test_alignment():
    assert s.score_batch(None, [({"rows": []}, [])]) == []
    with pytest.raises(ValueError):
        s.score_batch(None, [({"rows": [{}]}, [])])


@pytest.mark.skipif(os.getenv("STOP_FIXTURE") != "1", reason="Cython and pinned artifacts")
def test_trunk():
    game = s.collect(172)
    assert (game[0]["winner"], game[0]["turns"]) == (3, 71)
    rows = s.score_batch(s.student(), [game])
    assert rows
    for r in rows:
        assert s.category(r["plan"]) == r["kind"]
        assert all(0 <= v <= 1 for k in ("t12s", "outcome") for v in r[k])
    print(s.c.base.PRECISION, len(rows))
