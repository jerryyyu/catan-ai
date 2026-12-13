"""Plan fresh #425 continuation boards. No seed allocation or result admission.

The #426 sensitivity grid describes cost at the assumed SD. An actual paired
normal lower bound also imposes an SD floor. Use the repository threshold,
and bound joint misses by a union bound because the two policies may share
boards. One observation is the four-seat mean on a single board per policy.
"""

import json
import math
from statistics import NormalDist

from catan_ai.inference import DEFAULT_SD_FLOOR
from catan_ai.power import gate_threshold

POLICIES = ("hybrid158", "full500")
MAX_BOARDS = 1_000_000


def plan(sigma, lift, *, candidates=1, power=.8):
    """Minimum common N for one prespecified candidate to pass both policies.

    Allocate type I error across all candidate-policy pairs. Target joint
    power for a given candidate with the declared effect and SD on both
    policies. This is a normal planning approximation with plug-in variance.
    """
    for x in (sigma, lift, power):
        if type(x) not in (int, float) or not 0 < x < 1:
            raise ValueError("expected a finite positive fraction below one")
    if type(candidates) is not int or not 1 <= candidates <= MAX_BOARDS:
        raise ValueError("invalid candidate family")
    panels = len(POLICIES)
    gates = dict(minimum_paired_win_lift=0., minimum_paired_lcb=0.)

    def evaluate(n):
        bar = gate_threshold(gates, "paired_normal", panels, n, sigma, DEFAULT_SD_FLOOR, candidates)
        p = NormalDist().cdf((lift - bar) * math.sqrt(n) / sigma)
        return max(0., 1 - panels * (1 - p)), bar

    lo, hi = 128, MAX_BOARDS
    if evaluate(hi)[0] < power:
        raise ValueError("infeasible within board budget")
    while lo < hi:
        mid = (lo + hi) // 2
        if evaluate(mid)[0] >= power:
            hi = mid
        else:
            lo = mid + 1
    bound, threshold = evaluate(lo)
    return dict(
        policies=POLICIES, candidates=candidates, boards_per_policy=lo,
        alternative_effect=lift, planning_sigma=sigma, sd_floor=DEFAULT_SD_FLOOR,
        alpha_per_comparison=.05 / (panels * candidates), power=power,
        joint_power_lower_bound=bound, planning_threshold=threshold,
    )


if __name__ == "__main__":
    print(json.dumps([plan(sd, lift) for sd in (.05, .10, .20) for lift in (.0025, .005, .01)], indent=2))
