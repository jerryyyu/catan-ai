import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("torch")
from scripts import joint_action_pilot as p  # noqa: E402


def sample():
    rows = [
        dict(seed=p.FIRST + i, policy="full500", turns=80, winner=0, seconds=1, decisions=[None] * 4, lift=0.0)
        for i in range(p.COUNT)
    ]
    rows[0]["decisions"][1] = dict(
        seat=1, turn=40, changed=True, control="end_turn", candidate="build_road", outcome=dict(winner=1, turns=72)
    )
    rows[0]["decisions"][2] = dict(
        seat=2, turn=41, changed=True, control="build_city", candidate="end_turn", outcome=dict(winner=2, turns=81)
    )
    rows[0]["decisions"][3] = dict(
        seat=3, turn=42, changed=False, control="end_turn", candidate="end_turn", outcome=dict(winner=0, turns=80)
    )
    rows[0]["lift"] = 0.5
    return rows


def test_clustered_denominator():
    result = p.summary(sample(), "full500")
    assert result["changed_boards"] == 1 and result["inspect"]
    assert result["changed"] == 2 and result["missing"] == 4 * p.COUNT - 3
    assert result["added_stops"] == result["removed_stops"] == 1
    assert result["lift"] == 0.5 / p.COUNT
    assert result["board_sd"] == pytest.approx(0.5 / p.COUNT**0.5)
    assert result == p.summary(sample(), "full500")


@pytest.mark.parametrize("defect", ["seat", "win", "agreement", "lift", "seed", "policy", "missing"])
def test_reject_corruption(defect):
    rows = sample()
    if defect == "seat":
        rows[0]["decisions"][1]["seat"] = 2
    if defect == "win":
        rows[0]["decisions"][1]["outcome"]["winner"] = None
    if defect == "agreement":
        rows[0]["decisions"][3]["outcome"]["turns"] = 82
    if defect == "lift":
        rows[0]["lift"] = 1
    if defect == "seed":
        rows[1]["seed"] = p.FIRST
    if defect == "policy":
        rows[0]["policy"] = "hybrid158"
    if defect == "missing":
        rows.pop()
    with pytest.raises(ValueError):
        p.summary(rows, "full500")


@pytest.mark.skipif("STOP_REFERENCE" not in os.environ, reason="requires sealed TRAIN archive")
def test_worker():
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing

    expected = p.archive(Path(os.environ["STOP_REFERENCE"]))
    # Exercise both policies in the same worker, including the warm student cache.
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        first, second = pool.map(p.collect, [(k, p.FIRST) for k in p.POLICIES])
    assert (first["winner"], first["turns"]) == expected[p.FIRST]
    assert first["policy_sha256"] != second["policy_sha256"]
    assert first["precision"] == second["precision"] == p.base.PRECISION


def test_board_cancellation_and_zero_variance():
    rows = sample()
    rows[0]["decisions"][0] = dict(
        seat=0, turn=43, changed=True, control="buy_dev", candidate="end_turn", outcome=dict(winner=1, turns=75)
    )
    rows[0]["decisions"][2]["outcome"]["winner"] = 1
    rows[0]["lift"] = 0
    r = p.summary(rows, "full500")
    assert r["seat_wins_gained"] == r["seat_wins_lost"] == r["cancelled_boards"] == 1
    assert r["nonzero_boards"] == r["board_sd"] == 0
    assert r["changed_boards"] == 1
    assert len(r["sensitivity"]["scenarios"]) == 9
    for scenario in r["sensitivity"]["scenarios"]:
        assert scenario["boards_per_policy"] > p.COUNT
        assert scenario["worker_hours"] == pytest.approx(scenario["boards_per_policy"] / 3600)


def test_normal_sensitivity_and_cost():
    import math
    from statistics import NormalDist

    r = p.sensitivity(3)
    for scenario in r["scenarios"]:
        z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.90)
        n = math.ceil((scenario["board_sd"] * z / scenario["lift"]) ** 2)
        assert scenario["boards_per_policy"] == n
        assert scenario["worker_hours"] == pytest.approx(n / 1200)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="board cost"):
            p.sensitivity(bad)
