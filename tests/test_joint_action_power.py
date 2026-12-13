import math
from pathlib import Path
from statistics import NormalDist
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from catan_ai.inference import paired_normal_lcb  # noqa: E402
from scripts.joint_action_power import plan  # noqa: E402


@pytest.mark.parametrize("sd", [.05, .10, .20, .30])
@pytest.mark.parametrize("family", [1, 3])
def test_matches_adjusted_normal_formula(sd, family):
    result = plan(sd, .005, candidates=family)
    normal = NormalDist()
    margin = normal.inv_cdf(1 - .05 / (2 * family)) * max(.25, sd)
    n = math.ceil(((margin + normal.inv_cdf(.90) * sd) / .005) ** 2)
    assert result["boards_per_policy"] == n
    assert result["joint_power_lower_bound"] >= .8
    assert result["planning_threshold"] == pytest.approx(margin / math.sqrt(n))
    if sd < .25:
        assert paired_normal_lcb([result["planning_threshold"]] * n, .025 / family) == pytest.approx(0.)


def test_minimum_and_infeasible():
    assert plan(.05, .15)["boards_per_policy"] == 128
    with pytest.raises(ValueError, match="infeasible"):
        plan(.2, .0001)


@pytest.mark.parametrize("bad", [0, -1, 1, True, float("inf"), float("nan")])
def test_invalid_parameters(bad):
    for args in ((bad, .01, .8), (.1, bad, .8), (.1, .01, bad)):
        with pytest.raises(ValueError):
            plan(*args[:2], power=args[2])


@pytest.mark.parametrize("bad", [True, 1.5, 0, -1, 1000001])
def test_invalid_candidate_count(bad):
    with pytest.raises(ValueError):
        plan(.1, .01, candidates=bad)
