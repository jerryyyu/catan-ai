from collections import Counter
from pathlib import Path
from unittest.mock import Mock
import pytest
from scripts import joint_mixed_teacher as t


def test_schedule():
    jobs = t.schedule()
    assert len(jobs) == 256
    assert Counter(p for s, r, p in jobs.values()) == dict(HGGG=128, HHGG=32, HGHG=32, HHHG=32, GGGG=32)
    assert {(s, r) for s, r, _ in jobs.values()} == {(s, r) for s in range(15840000, 15840064) for r in range(4)}


def example():
    return dict(
        pattern="HGGG",
        precision=t.PRECISION,
        ends=[[0, 1]],
        log=[["blue", {"type": "endTurn"}]],
        game=dict(
            seed=123,
            rotation=1,
            seats=[t.SPEC[k] for k in "GHGG"],
            winner_spec=t.SPEC["G"],
            winner_position=0,
            healthy=True,
            truncated=False,
            turn_order=["red", "blue", "orange", "white"],
            turns=2,
            actions=1,
            action_trace_sha256="a" * 64,
            plugin_diagnostics={
                str(i): dict(actions=1, errors=0, native_fallbacks=0, replay_mismatches=0) for i in (0, 2, 3)
            },
            **{k: [0] * 4 for k in ("defaults", "fallbacks", "reply_fallbacks", "bridge_errors", "rejected")},
        ),
    )


@pytest.mark.parametrize("field", ["rotation", "seed", "seats", "fallback", "ends"])
def test_corrupted(field):
    m = example()
    if field == "ends":
        m["ends"][0][0] = 1
    elif field == "fallback":
        m["game"]["plugin_diagnostics"]["0"]["native_fallbacks"] = 1
    elif field == "seats":
        m["game"]["seats"].reverse()
    else:
        m["game"][field] += 1
    with pytest.raises(ValueError):
        t.command(m, 123, 1, "HGGG")


def test_qualification(monkeypatch):
    m = example()
    cmd = {"op": "replay", "ends": [{"actor": 1}]}
    monkeypatch.setattr(t, "events", lambda *args, **kwargs: cmd)
    w = Mock()
    reply = [dict(digest="a" * 64, values=[0.1, 0.1, 0.2, 0.4])]
    w.call.return_value = reply
    rows = t.labels(w, m, 123, 1, "HGGG")
    assert w.call.call_args.args == (cmd,)
    assert rows[0]["winner_relative"] == 3 and rows[0]["policy"] == "H"
    assert t.describe(rows)["normalized_actor_brier"] == pytest.approx(0.125**2)
    for values in ([], [0] * 4, [1.1] * 4, [float("nan")] * 4):
        w.call.return_value = [dict(digest="a" * 64, values=values)]
        with pytest.raises(ValueError, match="output"):
            t.labels(w, m, 123, 1, "HGGG")
    w.call.side_effect = [reply, []]
    with pytest.raises(ValueError, match="drift"):
        t.labels(w, m, 123, 1, "HGGG")


@pytest.mark.skipif(not Path("runs/mix0210.json").exists(), reason="local TRAIN fixture")
def test_real_replay():
    m = t.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    worker = t.runtime()
    try:
        assert worker.identity == t.pinned(Path("runs/replay.json"), t.REPLAY)["teacher"]
        rows = t.labels(worker, m, 11608192, 3, "HGHG")
        assert Counter(r["policy"] for r in rows) == {"H": 31, "G": 32}
        assert rows[0]["observation"] == "e9cf23e936bf16143a3a20b8cd75453033171173db74d4cf3119b648a6ba2bee"
    finally:
        worker.close()
    m["game"]["winner_position"] = 1  # same policy, wrong seat
    with pytest.raises(ValueError, match="wrong outcome"):
        t.command(m, 11608192, 3, "HGHG")
