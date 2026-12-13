from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from scripts import joint_actor_readout as a  # noqa: E402


def test_same_games_and_counts():
    lengths = np.array([5, 3, 8, 1])
    mask = np.zeros((17, 4))
    mask[:, 2] = 1
    mask[[1, 3, 8, 9, 13, 16], 0] = 1
    chosen = a.indices(lengths, mask, np.random.default_rng(4))
    np.testing.assert_array_equal(chosen["hybrid"], [1, 3, 8, 9, 13, 16])
    np.testing.assert_array_equal(chosen["matched"], a.indices(lengths, mask, np.random.default_rng(4))["matched"])
    assert not np.array_equal(chosen["matched"], chosen["hybrid"])
    for rows in chosen.values():
        assert len(np.unique(rows)) == 6
        np.testing.assert_array_equal(np.bincount(np.repeat(np.arange(4), lengths)[rows]), [2, 0, 3, 1])
    for bad in [mask[:-1], mask[:, 0], mask + 0.5]:
        with pytest.raises(ValueError):
            a.indices(lengths, bad, np.random.default_rng(4))


def test_train_uses_only_features_and_hard_outcomes(monkeypatch):
    jobs = [dict(pattern="HGGG"), dict(pattern="GGGG")]
    counts = np.array([[7, 0, 202000], [8, 0, 201960]])
    h = np.zeros((403960, 4))
    h[:202000, 2] = 1
    h[:10] = [1, 0, 0, 0]
    x = np.arange(len(h), dtype=np.float32)[:, None]
    data = dict(x=x, y=np.eye(4, dtype=np.float32)[np.arange(len(h)) % 4], hybrid=h)
    monkeypatch.setattr(a.cache, "blocks", lambda folder, pins, role: [(jobs, counts, data)] if role == "train" else [])

    def fit(head, features, hard, masks):
        assert features.shape == (403960, 1)
        np.testing.assert_array_equal(hard.argmax(1), features[:, 0].astype(int) % 4)
        return {k: torch.from_numpy(features[v, 0]) for k, v in masks.items()}

    monkeypatch.setattr(a, "fit_pair", fit)
    heads, record = a.train(None, None, dict(training=counts.tolist()), None)
    assert record["rows"] == 10 and torch.equal(heads["hybrid"], torch.arange(10))
    assert (heads["matched"] < 202000).all()
    h[-1, 0] = 1
    with pytest.raises(AssertionError):
        a.train(None, None, dict(training=counts.tolist()), None)


def test_decision_and_reference_parity():
    keys = ["parent", "distilled", "t12s", "outcome"]
    scores = {k: dict(actor_brier=v, bin_error_sums=[0.0]) for k, v in zip(keys, [0.17, 0.14, 0.16, 0.15], strict=True)}
    delta = {
        k: dict(delta=0.01, ci95=[0.001, 0.02]) for k in ("parent_brier", "outcome_brier", "t12s_brier", "outcome_nll")
    }
    p = dict(driver_H=dict(boards=10, ends=100, metrics=scores, distilled_gain=delta))
    old = deepcopy(p)
    r = a.report(p, old)
    assert a.replicate(r)
    assert r["driver_H"]["metrics"]["matched"] == scores["parent"]
    for k in ("parent_brier", "outcome_brier", "t12s_brier"):
        changed = deepcopy(p)
        changed["driver_H"]["distilled_gain"][k]["ci95"][0] = 0
        assert not a.replicate(a.report(changed, old))
    delta["outcome_nll"]["delta"] = -0.01
    assert not a.replicate(a.report(p, old))
    delta["outcome_nll"]["delta"] = 0.01
    scores["t12s"]["bin_error_sums"] = [20.0]
    with pytest.raises(AssertionError):
        a.report(p, old)
    assert not a.replicate(a.report(p, p))


def test_match_independent_optimizers(monkeypatch):
    monkeypatch.setitem(a.f.CONFIG, "batch", 7)
    rng = np.random.default_rng(32)
    x = rng.normal(size=(30, 4)).astype(np.float32)
    y = np.eye(4, dtype=np.float32)[rng.integers(4, size=30)]
    head = torch.nn.Linear(4, 4).requires_grad_(False)
    masks = dict(hybrid=np.arange(19), matched=np.arange(11, 30))
    pair = a.fit_pair(head, x, y, masks)
    for key, rows in masks.items():
        hard = torch.from_numpy(y[rows])
        ref, _ = a.f.train(head, torch.from_numpy(x[rows]), hard, hard)
        for k, v in ref.state_dict().items():
            torch.testing.assert_close(pair[key].state_dict()[k], v, atol=0, rtol=0)
