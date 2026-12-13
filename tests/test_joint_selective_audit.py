from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_selective_audit as audit  # noqa: E402


def test_decomposition_and_shift():
    x = np.zeros((2, 2, 4, 4))
    y = np.arange(4)
    v = audit.losses(x, y)
    np.testing.assert_allclose(v[..., 0], np.log(4))
    np.testing.assert_allclose(v[0, 0, :, 2], [0, *([np.log(3)] * 3)])
    np.testing.assert_allclose(v[..., 1] + v[..., 2], v[..., 0])
    np.testing.assert_allclose(v, audit.losses(x + 900, y))
    with pytest.raises(ValueError):
        audit.losses(x, y - 1)
    x[0, 1, 0, 0] = np.nan
    with pytest.raises(ValueError):
        audit.losses(x, y)


def test_cross_effects_and_game_resampling():
    x = np.zeros((2, 2, 4, 4))
    x[0, 1] = 2
    x[1, 0] = 4
    x[1, 1, :3] = 8
    m = audit.summarize(x, [3, 1])
    np.testing.assert_allclose(np.array(m["effects"])[:, 0], [6, 4, 2, 0])
    assert m["lower"][0][0] == 0 and m["upper"][0][0] == 8
    with pytest.raises(ValueError):
        audit.summarize(x, [3, 2])


def test_saved_logits_and_masks_must_match():
    logits = torch.zeros(2, 2, 3, 4)
    logits[1, 1, :, 0] = 2
    dev = [torch.zeros(3) for _ in range(5)]
    stored = dict(
        labels=dev[1],
        public=dev[2],
        total=dev[3],
        masked=dev[4],
        counts=[1, 2],
        linear=audit.ref.actor(logits[0, 0]),
        tuned=audit.ref.actor(logits[1, 1]),
    )
    audit.check_dev(stored, dev, [1, 2], logits)
    for k in ("masked", "tuned", "labels"):
        with pytest.raises(AssertionError):
            audit.check_dev({**stored, k: stored[k] + 1}, dev, [1, 2], logits)
