import math
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_mean_panel as m  # noqa:E402


def rows(values):
    return [([dict(type=k)], v, None) for k, v in zip(("a", "b", "c"), values, strict=True)]


def test_mean_can_choose_third_plan_and_uses_probabilities():
    picks = m.choose_plans(rows([10, -2, 1]), rows([-2, 10, 1]))
    assert [picks[k][0]["type"] for k in m.ARMS] == ["a", "b", "c"]
    assert m.choose_plans(rows([math.inf, 0, 1]), rows([math.inf, 1, 0])) is None
    assert m.choose_plans([], []) is None
    assert m.probability(-1000) == 0
    with pytest.raises(ValueError, match="forced"):
        m.choose_plans(rows([math.inf, 0, 1]), rows([1, 2, 3]))
    for score in (-math.inf, math.nan):
        with pytest.raises(ValueError, match="score"):
            m.choose_plans(rows([score, 0, 1]), rows([1, 2, 3]))
    with pytest.raises(ValueError, match="menus"):
        m.choose_plans(rows([1, 0, 1]), rows([1, 2, 3])[::-1])


def test_power_and_both_gates():
    assert m.declaration() and m.base.check_design(m.DESIGN)["panel_pass_probability"] >= 0.9
    fork = dict(
        seat=2,
        turn=45,
        groups=[0, 1, 2],
        unique=3,
        outcomes={k: dict(winner=2 if k == "mean" else 0, turns=56) for k in m.ARMS},
    )
    blocks = [
        dict(
            seed=m.DESIGN["start"] + i,
            precision=m.base.PRECISION,
            turns=60,
            winner=1,
            forks=[None, None, fork if i % 2 else None, None],
            timings=[(0.1, 0.2, 3)],
        )
        for i in range(1024)
    ]
    result = m.summary(blocks)
    assert result["advance"] and result["tests"]["mean-zero"]["lift"] == 0.125
    fork["outcomes"]["zero"]["winner"] = 2
    assert not m.summary(blocks)["advance"]


def test_reused_cython_fixture():
    if m.base.BACKEND != "cython" or os.getenv("CATAN_TILES_ACCEL") != "1" or not Path("runs/polished.npz").exists():
        pytest.skip("requires native Accelerate and local exports")
    control = m.base.cluster(172)
    row = m.cluster(172)
    assert row["timings"] and (row["winner"], row["turns"]) == (control["winner"], control["turns"])
    for fork in filter(None, row["forks"]):
        assert set(fork["outcomes"]) == set(m.ARMS)


def test_partial_card_not_a_handoff():
    from types import SimpleNamespace

    def state(phase):
        return SimpleNamespace(winner=None, current=0, phase=phase, legal_actions=lambda seat: [{"type": "end_turn"}])

    active, pending = state("actions"), state("free_roads")
    card = [{"type": "play_development", "card": "road_building"}]
    stop = ([], 0.0, active)
    road = card + [{"type": "build_road", "edge": [0, 1]}]
    control = [stop, (card, 1.0, pending), (road, -1.0, active)]
    zero = [stop, (card, 3.0, pending), (road, 2.0, active)]
    picks = m.complete_picks(control, zero, 0)
    assert picks["zero"] == road and picks["t12s"] == []
    assert m.complete_picks(control[:2], zero[:2], 0) is None
    with pytest.raises(ValueError, match="eligibility"):
        m.complete_picks(control, [stop, (card, 3.0, active), zero[2]], 0)
    with pytest.raises(ValueError, match="immediate"):
        m.complete_picks(control[1:], zero[1:], 0)
