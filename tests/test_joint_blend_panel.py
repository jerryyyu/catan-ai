from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_blend_panel as b  # noqa: E402


def test_weight_by_rows_and_resample_whole_games():
    a = dict(winner=0, t12s=1.0, polish=0.0, mean=0.5, total=9)
    c = dict(a, winner=1, total=7)
    games = {1: [a] * 3, 2: [c]}
    result = b.summarize(games)
    assert result["gain"] == [0.0, 0.5]
    assert result["lower"] == [-0.25, -0.25]
    assert not result["advance"]
    assert b.summarize(games, True) == dict(rows=3, games=1, brier=dict(t12s=0.0, polish=1.0, mean=0.25))
    with pytest.raises(ValueError, match="invalid probability"):
        b.summarize({1: [dict(a, polish=np.nan)]})


def test_both_comparisons_required():
    rows = [dict(winner=y, t12s=0.0, polish=1.0, mean=0.5) for y in (0, 1)]
    assert b.summarize({1: rows, 2: rows})["advance"]
    with pytest.raises(ValueError, match="changed DEV"):
        b.split(dict(dev=[("greedy-91", 0)], train=[]))


def test_selected_parity_private_boundary_and_total(monkeypatch):
    p = b.panel
    model = p.JointModel(p.board_layout(), width=64).eval()
    graph = np.zeros((2, p.GLOBAL + 1, model.project.in_features), dtype=np.float32)
    graph[1, p.GLOBAL - 4, 17] = 0.4
    from catan_ai.unified_history import HISTORY

    data = dict(graph=graph, history=np.zeros((2, HISTORY), dtype=np.int64))
    rows = [dict(index=1, winner=0, points=7, t12s=0.35)]
    monkeypatch.setattr(p, "checked_rows", lambda d, r: r)
    (row,) = b.score(model, data, rows, True)
    assert row["total"] == 9 and row["mean"] == (0.35 + row["polish"]) / 2
    graph[1, p.GLOBAL - 1, 17] = 0.2
    with pytest.raises(ValueError, match="private"):
        b.score(model, data, rows, False)
