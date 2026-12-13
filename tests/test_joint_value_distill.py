from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_value_distill as d  # noqa: E402


def test_no_advance_on_control_only_win():
    parent = np.tile([100.0, 15.0, 110.0], (80, 1))
    control = parent + [0, 0.2, 1]
    assert not d.compare(parent, control, parent - [0, 0.01, 0])["advance"]
    assert not d.compare(parent, control, parent - [0, 0.1, -0.1])["advance"]
    assert not d.compare(control, parent, parent + [0, 0.01, 0])["advance"]
    assert d.compare(parent, control, parent - [0, 0.1, 0])["advance"]
    with pytest.raises(ValueError, match="unmatched"):
        d.compare(parent, control, parent + [1, 0, 0])


def test_reject_wrong_teacher_position_and_mass():
    g = dict(indices=[4], values=[[0.1, 0.2, 0.1, 0.1]])
    torch.testing.assert_close(d.soft(g, [4]), torch.tensor([[0.2, 0.4, 0.2, 0.2]]))
    with pytest.raises(ValueError):
        d.soft(g, [5])
    for invalid in ([0] * 4, [1, -1, 1, 1], [np.nan] * 4, [1, 2, 1, 1], [0.1] * 3):
        with pytest.raises(ValueError):
            d.soft(dict(g, values=[invalid]), [4])


def test_pinned_order(monkeypatch):
    import hashlib
    import json

    games = [["greedy-31", i] for i in range(11504)]
    dev = [["greedy-42", i] for i in range(11504, 12512)]
    for role, rows in [("TRAIN", games), ("DEV", dev)]:
        monkeypatch.setattr(d, role, hashlib.sha256(json.dumps([s for _, s in rows]).encode()).hexdigest())
    meta = dict(roles=dict(train=games, dev=dev))
    labels = dict(selection=games[:10000], files=dict.fromkeys(str(i) for i in range(10000)))
    assert list(map(len, d.split(meta, labels))) == [10000, 1008]
    labels["selection"].reverse()
    with pytest.raises(ValueError):
        d.split(meta, labels)
