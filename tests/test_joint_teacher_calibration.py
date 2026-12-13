import numpy as np
import pytest
from scripts import joint_teacher_calibration as c


def test_relative_driver_and_split():
    job = dict(seed=9, pattern="HGHG", rotation=3, role="train")
    row = dict(actor=0, policy="G", values=[0.1, 0.2, 0.3, 0.2], winner_relative=3)
    side = dict(input=dict(job, ends=1), rows=[row])
    q, h, y = c.game(side, job)
    np.testing.assert_allclose(q, [[0.125, 0.25, 0.375, 0.25]])
    assert h.tolist() == [[0, 1, 0, 1]] and y.tolist() == [3]
    with pytest.raises(ValueError, match="assignment"):
        c.game(side, dict(job, role="dev"))
    with pytest.raises(ValueError, match="driver"):
        c.game(dict(side, rows=[dict(row, policy="H")]), job)
    with pytest.raises(ValueError, match="probabilities"):
        c.game(dict(side, rows=[dict(row, values=[0] * 4)]), job)


def test_recover_both_effects_and_require_both_controls(monkeypatch):
    monkeypatch.setitem(c.PLAN, "draws", 200)
    h = np.eye(4)
    ratios = np.array([2, 1, 1, 1])[None, :] * (h + 1)
    y = np.repeat(np.tile(np.arange(4), 4), ratios.ravel().astype(int))
    h = np.repeat(np.repeat(h, 4, axis=0), ratios.ravel().astype(int), axis=0)
    q = np.full(h.shape, 0.25)
    actor = c.fit(q, h, y, False)
    assert actor[1] == 0
    both = c.fit(q, h, y, True)
    np.testing.assert_allclose(both, np.log([2, 2]), atol=1e-7)
    data = q, h, y
    v = c.totals(data, [np.zeros(2), actor, both])
    assert c.compare({"HGGG": [v, v]})["justify_student_test"]
    v[3] = v[4]
    assert not c.compare({"HGGG": [v, v]})["justify_student_test"]
