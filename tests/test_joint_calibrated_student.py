from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts import joint_calibrated_student as s  # noqa: E402


def test_correction_affects_only_label_mixture():
    q = np.full((4, 4), 0.25)
    y = np.eye(4, dtype=np.float32)
    rows = dict(q=q, y=y, hybrid=np.eye(4), soft=0.75 * y + 0.25 * q.astype(np.float32))
    np.testing.assert_array_equal(s.corrected(rows, [0, 0]), rows["soft"])
    result = s.corrected(rows, [0, -np.log(2)])
    np.testing.assert_allclose(result, 0.75 * y + 0.25 * (2 - y) / 7)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result.sum(1), 1)
    with pytest.raises(AssertionError):
        s.corrected(dict(rows, soft=y), [0, 0])


def test_gate_requires_both_controls_and_no_global_regression():
    def stat(x):
        return dict(delta=x, ci95=[x - 0.0001, x + 0.0001])

    h = dict(outcome_brier=stat(0.0005), uncorrected_brier=stat(0.0003), t12s_brier=stat(-0.001))
    a = dict(outcome_brier=stat(0), outcome_nll=stat(0))
    r = dict(driver_H=dict(corrected_gain=h), all=dict(corrected_gain=a))
    assert s.decision(r) == dict(replicate=True, hybrid_over_t12s=False)
    for block, key, value in [
        (a, "outcome_nll", -1e-6),
        (a, "outcome_brier", -1e-6),
        (h, "outcome_brier", 0.00049),
        (h, "uncorrected_brier", 0.0001),
    ]:
        old = block[key]
        block[key] = stat(value)
        assert not s.decision(r)["replicate"]
        block[key] = old


def test_relabel_panels_and_reject_control_drift():
    base = dict(boards=2, ends=5, metrics=dict(parent=0.0, distilled=1.0, outcome=2.0, t12s=3.0))
    new = deepcopy(base)
    new["metrics"].update(parent=1.0, distilled=4.0)
    new["distilled_gain"] = dict(parent_brier=5.0)
    r = s.report({"all": new}, {"all": base})["all"]
    assert r["metrics"] == dict(uncorrected=1.0, corrected=4.0, outcome=2.0, t12s=3.0)
    assert r["corrected_gain"] == dict(uncorrected_brier=5.0)
    new["metrics"]["parent"] = 0.0
    with pytest.raises(AssertionError):
        s.report({"all": new}, {"all": base})


def test_reject_changed_cache():
    valid = dict(
        source=dict(head=s.CACHE_HEAD, dirty=False),
        primary=s.cache.PRIMARY,
        full=s.f.FULL_MODEL,
        capture=s.cal.CAPTURE,
        labels=s.cal.LABELS,
        backend="cython",
        threads=1,
        precision=s.t.PRECISION,
        parity_atol=1e-10,
        train_head_atol=0,
        max_t12s_error=0,
        shards={f"shard-{i:02d}": {} for i in range(32)},
    )
    s.validate(valid)
    for change in [dict(shards={}), dict(primary="oops"), dict(train_head_atol=1e-6), dict(max_t12s_error=np.nan)]:
        with pytest.raises(ValueError):
            s.validate(dict(valid, **change))
