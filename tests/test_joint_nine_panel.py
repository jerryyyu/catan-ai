import sys
from pathlib import Path
import os
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_nine_panel as n  # noqa: E402


def test_choices():
    trade = {"type": "bank_trade"}
    road = {"type": "build_road"}
    rows = [([], (0.1, 0.1, 0.1, 0.1)), ([trade], (0.8, 0.3, 0.6, 0.4)), ([trade, road], (0.8, 0.5, 0.5, 0.9))]
    assert n.choose(rows) == dict(raw=[trade], calibrated=[trade], blend=[trade, road])
    with pytest.raises(ValueError):
        n.choose(rows[1:])


def test_contrasts():
    branch = dict(
        seat=1,
        turn=70,
        unique=2,
        plan_groups=[0, 0, 2],
        outcomes={k: dict(winner=1 if k == "blend" else 3, turns=82) for k in n.ARMS},
    )
    row = dict(forks=[None, branch, None, None], winner=2, turns=75, visits=[0, 1, 0, 0], menus=[0, 1, 0, 0])
    assert n.diffs(row) == dict(raw=0.25, calibrated=0.25)
    branch["outcomes"]["calibrated"]["winner"] = 0
    with pytest.raises(ValueError):
        n.diffs(row)


def test_zero_and_power():
    assert n.base.check_design(n.DESIGN)["panel_pass_probability"] >= 0.95
    row = dict(forks=[None] * 4, winner=2, turns=75, visits=[0] * 4, menus=[0] * 4)
    result = n.summary([dict(row, seed=n.DESIGN["start"] + i) for i in range(n.DESIGN["seeds_per_panel"])])
    assert not result["advance"] and result["seats"] == 8192 and result["forks"] == 0


@pytest.mark.skipif(not os.getenv("NINE_PANEL_CONTROL"), reason="local Cython and frozen weights")
def test_control():
    import json

    n.declaration()
    n.critic()
    row = n.cluster(172)
    n.diffs(row)
    baseline = json.loads(Path(os.environ["NINE_PANEL_CONTROL"]).read_bytes())
    assert (row["winner"], row["turns"]) == (baseline["winner"], baseline["turns"])
    print("matched trunk", row["winner"], row["turns"], row["visits"], row["menus"])
