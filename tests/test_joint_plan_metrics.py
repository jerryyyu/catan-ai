import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scripts.joint_plan_metrics import LOG_FLOOR, paired_metrics  # noqa: E402


def test_terminal_predictions_and_ties():
    m = paired_metrics([0], [[0, 1]], [[0, 1]], [[0.5, 0.5]], boards=1, draws=10, seed=1)
    assert m["plan_log_loss"]["pilot"] == 0
    assert m["plan_log_loss"]["baseline"] == pytest.approx(np.log(2))
    assert m["advantage_mse"]["delta"] == -1
    assert m["advantage_bias"]["baseline"] == -1
    assert m["choice_win"]["delta_ci95"] == [1, 1]
    wrong = paired_metrics([0], [[0, 1]], [[1, 0]], [[0, 1]], boards=1, draws=10, seed=1)
    assert wrong["plan_log_loss"]["pilot"] == pytest.approx(-np.log(LOG_FLOOR))
    assert wrong["advantage_mse"]["pilot"] == 4


def test_resample_whole_boards_even_if_unequal_or_empty():
    ids = np.array([0, 0, 0, 1, 2, 3, 4, 5])
    y = np.array([[0, 1]] * 3 + [[1, 0]] * 5)
    m = paired_metrics(ids, y, y * 0 + [0, 1], y * 0 + [1, 0], boards=7, draws=500, seed=42)
    draws = np.random.default_rng(42).integers(7, size=(500, 7))
    actual = y[:, 1] - y[:, 0]
    values = [np.concatenate([actual[ids == j] for j in draw]).mean() for draw in draws]
    assert m["choice_win"]["delta"] == m["realized_advantage"] == -0.25
    assert m["choice_win"]["delta_ci95"] == pytest.approx(np.quantile(values, [0.025, 0.975]))


@pytest.mark.parametrize(
    "index,bad", [(0, [-1]), (0, [1]), (0, [0.5]), (1, [[0.2, 0]]), (2, [[np.nan, 0]]), (2, [[1.1, 0]]), (3, [[0.8]])]
)
def test_reject_misalignment(index, bad):
    args = [[0], [[1, 0]], [[0.3, 0.5]], [[0.5, 0.4]]]
    args[index] = bad
    with pytest.raises(ValueError):
        paired_metrics(*args, boards=1, draws=10, seed=123)


@pytest.mark.skipif("STOP_REFERENCE" not in os.environ, reason="requires sealed #405")
def test_archived_comparison():
    pytest.importorskip("torch")
    from scripts import joint_stop_score as m

    _, games = m.replay.reference(Path(os.environ["STOP_REFERENCE"]))
    rows = [r for game in games.values() for r in game["rows"]]
    assert len(rows) == 1792
    for kind in ["all", "road", "trade_build"]:
        chosen = [r for r in rows if kind == "all" or r["kind"] == kind]
        report = m.report(chosen, "outcome", "t12s")
        x = report["plan_metrics"]
        assert x["choice_win"]["delta_ci95"] == report["win_delta"]["ci95"]
        if kind == "all":
            assert x["plan_log_loss"]["delta"] == pytest.approx(0.0228507, abs=1e-7)
            assert x["predicted_advantage"]["delta"] == pytest.approx(0.0257673, abs=1e-7)
            assert x["advantage_mse"]["delta_ci95"] == pytest.approx([-0.001877, 0.0030448], abs=1e-7)
