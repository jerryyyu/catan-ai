"""Descriptive two-plan diagnostics. Positive advantage means preferring the second plan."""

import numpy as np

LOG_FLOOR = 1e-12


def _metrics(p, y):
    if p.shape != y.shape or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("invalid plan probabilities")
    # Bound only the likelihood of the observed event. Preserve exact wins and losses elsewhere.
    likelihood = np.where(y == 1, p, 1 - p)
    advantage = p[:, 1] - p[:, 0]
    error = advantage - (y[:, 1] - y[:, 0])
    return {
        "plan_log_loss": -np.log(np.maximum(likelihood, LOG_FLOOR)).mean(axis=1),
        "predicted_advantage": advantage,
        "advantage_bias": error,
        "advantage_mse": error**2,
        "choice_win": y[np.arange(len(y)), p.argmax(axis=1)],
    }


def paired_metrics(board_ids, labels, pilot, baseline, *, boards, draws, seed):
    """Weight eligible pairs equally and resample whole boards, including boards with zero pairs.

    Board IDs index the declared population from zero. All deltas are pilot minus
    baseline. Ties choose the first plan. The intervals are unadjusted diagnostics.
    """
    ids = np.asarray(board_ids)
    y = np.asarray(labels, dtype=np.float64)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or ids.min() < 0 or ids.max() >= boards:
        raise ValueError("invalid board IDs")
    if y.shape != (len(ids), 2) or not np.isin(y, (0, 1)).all():
        raise ValueError("expected two binary outcomes per pair")
    a = _metrics(np.asarray(pilot, dtype=np.float64), y)
    b = _metrics(np.asarray(baseline, dtype=np.float64), y)
    ids = ids.astype(np.intp)
    samples = np.random.default_rng(seed).integers(boards, size=(draws, boards))
    counts = np.bincount(ids, minlength=boards)[samples].sum(axis=1)
    if not counts.size or counts.min() == 0:
        raise ValueError("empty bootstrap replicate")

    result = dict(realized_advantage=float((y[:, 1] - y[:, 0]).mean()), log_floor=LOG_FLOOR)
    for key in a:
        delta = a[key] - b[key]
        totals = np.bincount(ids, weights=delta, minlength=boards)
        distribution = totals[samples].sum(axis=1) / counts
        result[key] = dict(
            pilot=float(a[key].mean()),
            baseline=float(b[key].mean()),
            delta=float(delta.mean()),
            delta_ci95=np.quantile(distribution, [0.025, 0.975]).tolist(),
        )
    return result
