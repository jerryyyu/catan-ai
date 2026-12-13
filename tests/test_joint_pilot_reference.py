from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import joint_pilot_reference as ref


def test_alignment():
    record = dict(game=dict(winner_position=0), ends=[[12, 3]])
    row = dict(actor=3, index=12, winner_relative=1, policy="H")
    ref.aligned(record, [row], 3, "HGGG")
    for key, value in dict(actor=0, index=13, winner_relative=3, policy="G").items():
        with pytest.raises(ValueError, match="alignment"):
            ref.aligned(record, [{**row, key: value}], 3, "HGGG")
    with pytest.raises(ValueError, match="missing"):
        ref.aligned(record, [], 3, "HGGG")


def test_drift(monkeypatch):
    bot = Mock()
    monkeypatch.setattr(ref, "views", lambda steps: [SimpleNamespace(seat=1)])
    monkeypatch.setattr(ref, "encode_world", lambda world, seat: [])
    bot._logits.return_value = [1.0]
    bot._score_sequences.return_value = [([], 0.0, None)]
    with pytest.raises(ValueError, match="drift"):
        ref.score(bot, [])
    for invalid in [[], [float("nan")], [1, 2]]:
        with pytest.raises(ValueError, match="invalid T12s"):
            ref.probabilities(invalid, 1)


@pytest.mark.skipif(not Path("runs/mix0210.json").exists(), reason="local TRAIN fixture")
def test_reference():
    record = ref.t.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    steps = ref.t.command(record, 11608192, 3, "HGHG")["ends"]
    rows, drift = ref.score(ref.planner(), steps)
    assert len(rows) == 63
    assert [row["actor"] for row in rows] == [a for _, a in record["ends"]]
    assert drift <= ref.TOL
    print("T12s handoffs", len(rows), "max error", drift)
    steps[0]["actor"] = (steps[0]["actor"] + 1) % 4
    with pytest.raises(ValueError, match="wrong actor"):
        list(ref.views(steps))
