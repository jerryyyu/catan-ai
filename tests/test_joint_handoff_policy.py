from pathlib import Path
import sys
from unittest.mock import Mock
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_handoff_policy as h  # noqa: E402

END = [4, "END_TURN", 1.0]
ROAD = [1, "BUILD_ROAD", 2.0]


def test_preference_and_ties():
    assert h.preference([END])["forced"]
    result = h.preference([ROAD, END])
    assert result["gap"] == 1 and result["end_rank"] == 2 and result["top"] == "BUILD_ROAD"
    assert result["end_probability"] == pytest.approx(0.26894142137)
    tie = h.preference([[1, "BUILD_ROAD", 1.0], END])
    assert tie["end_rank"] == 2 and tie["gap"] == 0


@pytest.mark.parametrize(
    "menu", [[], [ROAD], [END, ROAD], [ROAD, ROAD, END], [END, [5, "END_TURN", 2]], [[1, "ROAD", float("nan")], END]]
)
def test_invalid_menu(menu):
    with pytest.raises(ValueError):
        h.preference(menu)


def test_control_veto():
    forced = h.preference([END])
    choice = h.preference([END, [6, "BUILD_ROAD", 0.0]])
    disagree = h.preference([ROAD, END])
    for bad in ([forced], [choice, disagree]):
        result = h.summarize({"G": bad, "H": [disagree]})
        assert not result["qualified"] and "hybrid" not in result
    result = h.summarize({"G": [choice], "H": [forced, disagree]})
    assert result["hybrid"] == dict(
        total=2, choices=1, forced=1, continue_count=1, strong=1, alternatives={"BUILD_ROAD": 1}
    )


def test_teacher_receives_filtered_only(monkeypatch):
    monkeypatch.setattr(h.t, "command", lambda *_: dict(op="replay", ends=[dict(actor=1)]))
    w = Mock()
    w.call.return_value = [dict(digest="a", values=[0.25] * 4, menu=[END])]
    row = dict(actor=1, index=13, policy="H", values=[0.25] * 4, observation="a")
    args = (w, dict(ends=[[13, 1]], log="private"), (8, 1, "HGGG"), dict(seed=8, rotation=1, rows=[row]))
    assert h.replay(*args)[0]["forced"]
    w.call.assert_called_once_with(dict(op="handoff_policy", ends=[dict(actor=1)]))
    for key, v in dict(actor=0, index=2, policy="G", values=[0.1] * 4, observation="b").items():
        with pytest.raises(ValueError, match="teacher mismatch"):
            h.replay(*args[:-1], dict(args[-1], rows=[dict(row, **{key: v})]))


@pytest.mark.skipif(not Path("runs/mix0210.json").exists(), reason="local TRAIN fixture")
def test_mixed_policy():
    m = h.t.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    job = (11608192, 3, "HGHG")
    w = h.t.runtime()
    try:
        prior = dict(seed=job[0], rotation=3, rows=h.t.labels(w, m, *job))
        rows = h.replay(w, m, job, prior)
        assert len(rows) == 63
        result = h.summarize({k: [r for r in rows if r["policy"] == k] for k in "GH"})
        assert result["qualified"] and result["greedy"]["choices"] == 17
        assert result["hybrid"]["alternatives"] == {"BUILD_ROAD": 1}
    finally:
        w.close()
