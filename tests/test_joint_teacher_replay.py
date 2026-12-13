from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_replay_worker as w, joint_teacher_replay as r  # noqa: E402


def test_settle_before_mask_and_close():
    calls = []
    game = NS(num_players=4, current_player_index=0, playable_actions=[])

    def settle(entry):
        calls.append(entry)
        game.playable_actions.append(NS(action_type=NS(name="END_TURN")))

    seat = NS(
        log=NS(settle=lambda: ["victimless"]),
        _step=settle,
        feed=lambda _: None,
        replay=NS(game=game),
        over=False,
        memory=False,
        mismatches=lambda _: [],
        seat=0,
        close=lambda: calls.append("closed"),
    )
    native = NS(action_space=NS(size=2, index=lambda *_: 1), encode=lambda *_: np.array([9.0, 0.0, 0.0]))
    req = dict(ends=[dict(color="blue", id="id", state={}, events=[], actor=0)])
    bridge = NS(OpenHexSeat=lambda *_: seat)
    assert w.extract(native, bridge, req).tolist() == [[9.0, 0.0, 1.0]]
    assert calls == ["victimless", "closed"]
    seat.mismatches = lambda _: ["wrong hand"]
    with pytest.raises(ValueError, match="drift"):
        w.extract(native, bridge, req)
    assert calls[-1] == "closed"


def test_byte_parity_required_even_if_values_match(monkeypatch):
    monkeypatch.setattr(r, "events", lambda *_: {})
    values = [0.1, 0.2, 0.3, 0.4]
    poll = dict(
        color="blue",
        actions=[dict(type="endTurn")],
        records=[dict(kind="policy", values=values, observation_sha256="a")],
    )
    game = dict(polls=[poll], coverage=dict(end_turns=1), seed=1, seat_base=1, action_trace_sha256="x")
    worker = NS(call=lambda _: [dict(digest="b", values=values)])
    with pytest.raises(ValueError, match="observation"):
        r.check(worker, game)
    worker.call = lambda _: [dict(digest="a", values=values)]
    assert r.check(worker, game) == (1, 0.0)
