from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_stop_branches as b  # noqa: E402


@pytest.mark.skipif(not Path("runs/mix0210.json").exists(), reason="local TRAIN fixture")
def test_real_branch():
    m = b.t.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    job = (11608192, 3, "HGHG")
    w = b.t.runtime()
    try:
        prior = dict(seed=job[0], rotation=3, rows=b.t.labels(w, m, *job))
        stop = dict(rows=b.h.replay(w, m, job, prior))
        result = b.paired(w, m, job, prior, stop)
        assert len(result) == 1 and result[0]["kind"] == "BUILD_ROAD"
        assert not result[0]["terminal"]
    finally:
        w.close()


def test_bank_branch_privacy_and_replay(monkeypatch):
    from unittest.mock import Mock

    table = Mock()
    table.state.winner = None
    client = table.client.return_value
    client.event_cursor.return_value = 4
    client.get_state.return_value = {"state": {"actor_filtered": True}}
    client.get_events.return_value = ["visible"]
    table.submit.return_value = {"success": True}
    monkeypatch.setattr(b, "LocalTable", lambda _: table)
    monkeypatch.setattr(b, "fast_engine_type", lambda: lambda rng: Mock(rng=rng))
    actor = dict(color="red", actor=0, id="key", events=["roll"], state={})
    steps = [dict(color="blue", state="other private view"), actor]
    log = [["red", {"type": "rollDice"}], ["red", {"type": "endTurn"}], ["blue", {"type": "rollDice"}]]
    wire = dict(type="tradeWithBank", offering={"ore": 4}, requesting={"wood": 1})
    menu = [[1, "END_TURN", 0.0], [4, "MARITIME_TRADE", 3.0]]
    root = dict(digest="root", menu=menu, values=[0.2] * 4)
    child = dict(digest="child", menu=menu[:1], values=[0.24] * 4)
    w = Mock()
    w.call.return_value = [root, child]
    result = b.branch(w, 1, log, 1, steps, wire, root)
    assert result["forced"]
    assert [call.args[1] for call in table.submit.call_args_list] == [log[0][1], wire, log[1][1]]
    client.get_events.assert_called_once_with(4)
    w.call.assert_called_once_with(
        dict(op="handoff_policy", ends=[actor, dict(actor, state={"actor_filtered": True}, events=["visible"])])
    )
    for bad in ([root, root], [dict(root, digest="wrong"), child]):
        w.call.return_value = bad
        with pytest.raises(ValueError, match="changed root"):
            b.branch(w, 1, log, 1, steps, wire, root)
    table.submit.return_value = {"success": False}
    with pytest.raises(ValueError, match="rejected"):
        b.branch(w, 1, log, 1, steps, wire, root)


def test_terminal_excluded_from_teacher_delta():
    rows = [
        dict(kind="BUILD_ROAD", terminal=True),
        dict(kind="BUILD_ROAD", terminal=False, root=[0.22] * 4, values=[0.23] * 4, next_top="END_TURN"),
    ]
    summary = b.summarize(rows)
    assert summary["BUILD_ROAD"]["terminal"] == 1
    assert summary["BUILD_ROAD"]["mean_actor_delta"] == pytest.approx(0.01)
    assert summary["MARITIME_TRADE"]["mean_actor_delta"] is None
