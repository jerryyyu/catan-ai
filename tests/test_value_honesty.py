"""scripts/value_honesty.py on made-up choices with a known amount of overrating."""
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import value_honesty as vh  # noqa: E402


@pytest.mark.parametrize('share', [1.0, 0.5])
def test_the_share_of_a_claim_that_comes_true_is_recovered(share):
    rng = np.random.default_rng(0)
    game = np.repeat(np.arange(20_000), 5)
    base, gain = rng.uniform(.1, .5, len(game)), rng.uniform(0, .4, len(game))
    won = (rng.random(len(game)) < base + share * gain).astype(float)
    got, half = vh.kept(np, base, gain, won, game)
    assert abs(got - share) < 1.5 * half and half < .05
    over, wide = vh.mean(np, base + gain - won, game)
    assert abs(over - (1 - share) * gain.mean()) < 1.5 * wide


def test_calibration_slope():
    rng = np.random.default_rng(1)
    logit = rng.normal(-1, 1, 200_000)
    won = (rng.random(len(logit)) < 1 / (1 + np.exp(-.7 * logit))).astype(float)
    assert abs(vh.calibration(np, logit, won) - .7) < .03
    assert abs(vh.calibration(np, rng.permutation(logit), won)) < .03
