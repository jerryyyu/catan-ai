from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_relabel_value as m  # noqa: E402


def test_bound_and_order():
    seen = []

    def submit(fn, item):
        seen.append(item)
        return NS(result=lambda: item)

    stream = m.bounded(NS(submit=submit), iter(range(7)), 3)
    assert next(stream) == 0 and seen == [0, 1, 2]
    assert list(stream) == list(range(1, 7))


def test_split_rejects_incomplete_pool():
    with pytest.raises(ValueError, match="split"):
        m.entries(dict(roles=dict(train=[["greedy-31", 123]], dev=[])))


@pytest.mark.parametrize("pick", [-100, 0])
def test_verified_handoff(monkeypatch, pick):
    graph = np.zeros((2, m.GLOBAL + 1, 16))
    for j, phase in enumerate(("actions", "roll")):
        graph[j, m.GLOBAL, m.PHASES.index(phase)] = 1
    data = dict(
        graph=graph,
        history=[[3], [1]],
        offsets=[0, 1, 1],
        labels=[[pick, 2, -100], [-100, 1, -100]],
        actions=np.array([[0, m.KINDS.index("end_turn")]]),
    )
    step = dict(actor=3, color="red", events=[], state=dict(board={}, turnOrder=[]))
    monkeypatch.setattr(m, "PublicHistory", lambda *_: NS(update=lambda _: []))
    monkeypatch.setattr(m, "history_ids", lambda *_: [3])
    monkeypatch.setattr(m, "BoardEncoder", lambda: NS(graph=lambda _: graph[0]))
    monkeypatch.setattr(m, "prepared_reconstruction", lambda _: lambda *a, **kw: (None, NS(seat=3), None))
    assert m.handoffs(data, 1, dict(ends=[step])) == [0]
    with pytest.raises(ValueError, match="end count"):
        m.handoffs(data, 1, dict(ends=[]))
    with pytest.raises(ValueError, match="outcome"):
        m.handoffs(data, 2, dict(ends=[step]))
    data["history"][0] = [4]
    with pytest.raises(ValueError, match="student"):
        m.handoffs(data, 1, dict(ends=[step]))
    data["history"][0] = [3]
    data["actions"][0, 1] = m.KINDS.index("build_city")
    with pytest.raises(ValueError, match="end turn"):
        m.handoffs(data, 1, dict(ends=[step]))
