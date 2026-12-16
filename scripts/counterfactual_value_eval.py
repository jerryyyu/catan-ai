"""Counterfactual within-turn plan-ranking gate & calibration-vs-discrimination value diagnostics.

Directly addresses the #305 / #369 failure mode where raw cross-game actor Brier improves via
marginal base-rate calibration while within-VP discrimination, unspent-hand build-vs-end ranking,
and interventional monotonicity regress.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import math

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -x))


def _binary_nll(probs: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    t = np.asarray(y, dtype=np.float64)
    return float(-np.mean(t * np.log(p) + (1.0 - t) * np.log(1.0 - p)))


def _mann_whitney_auc(scores: np.ndarray, y: np.ndarray) -> float | None:
    """Exact tie-aware ROC AUC via rank sum; returns ``None`` if single-class."""
    s = np.asarray(scores, dtype=np.float64)
    t = np.asarray(y, dtype=np.int64)
    pos = int((t == 1).sum())
    neg = len(t) - pos
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    t_sorted = t[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    pos_rank_sum = float(ranks[t_sorted == 1].sum())
    return (pos_rank_sum - 0.5 * pos * (pos + 1)) / (pos * neg)


def murphy_brier_decomposition(probs: np.ndarray, y: np.ndarray, *, n_bins: int = 10) -> dict[str, float]:
    """Exact Murphy (1973) decomposition: ``brier == reliability - resolution + uncertainty + within_bin``.

    On binned forecasts ``p_hat = bin_mean``, ``brier_binned = reliability - resolution + uncertainty``.
    Separates marginal calibration error (``reliability``, ``ece``, ``mean_bias``) from genuine
    predictive sharpness/discrimination (``resolution``).
    """
    p = np.asarray(probs, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    if p.ndim != 1 or p.shape != t.shape or len(p) == 0:
        raise ValueError('probs and y must be non-empty 1-D arrays of identical length')
    if np.any(~np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError('probs must lie in [0, 1]')
    n = len(p)
    base_rate = float(t.mean())
    uncertainty = base_rate * (1.0 - base_rate)
    brier = float(np.mean((p - t) ** 2))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    reliability = 0.0
    resolution = 0.0
    ece = 0.0
    binned_p = np.empty_like(p)
    for b in range(n_bins):
        mask = bin_idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        w = cnt / n
        o_b = float(t[mask].mean())
        f_b = float(p[mask].mean())
        binned_p[mask] = f_b
        reliability += w * (f_b - o_b) ** 2
        resolution += w * (o_b - base_rate) ** 2
        ece += w * abs(f_b - o_b)

    brier_binned = float(np.mean((binned_p - t) ** 2))
    return {
        'brier': brier,
        'brier_binned': brier_binned,
        'reliability': float(reliability),
        'resolution': float(resolution),
        'uncertainty': float(uncertainty),
        'ece': float(ece),
        'mean_pred': float(p.mean()),
        'base_rate': base_rate,
        'mean_bias': float(p.mean() - base_rate),
    }


def stratified_vp_auc(scores: np.ndarray, y: np.ndarray, vp_buckets: np.ndarray) -> dict:
    """Compute within-VP-bucket AUC (row-weighted, macro, and per-bucket).

    Eliminates trivial between-VP ordering so a model cannot hide weak within-tier
    discrimination behind marginal VP-level calibration.
    """
    s = np.asarray(scores, dtype=np.float64)
    t = np.asarray(y, dtype=np.int64)
    vp = np.asarray(vp_buckets, dtype=np.int64)
    if not (s.shape == t.shape == vp.shape) or s.ndim != 1 or len(s) == 0:
        raise ValueError('scores, y, and vp_buckets must be non-empty 1-D arrays of identical length')
    per_vp = {}
    w_sum = 0.0
    w_tot = 0
    aucs = []
    for bucket in sorted(set(vp.tolist())):
        mask = vp == bucket
        auc = _mann_whitney_auc(s[mask], t[mask])
        cnt = int(mask.sum())
        if auc is not None:
            per_vp[int(bucket)] = {'n': cnt, 'auc': float(auc)}
            w_sum += cnt * auc
            w_tot += cnt
            aucs.append(auc)
    return {
        'overall_auc': _mann_whitney_auc(s, t),
        'weighted_within_vp_auc': (w_sum / w_tot) if w_tot > 0 else None,
        'macro_within_vp_auc': float(np.mean(aucs)) if aucs else None,
        'eligible_rows': w_tot,
        'per_vp': per_vp,
    }


def _fit_platt(logits: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> tuple[float, float]:
    """Fit positive-slope Platt calibration ``sigmoid(a * logit + b)`` via damped Newton steps."""
    x = np.column_stack((logits, np.ones(len(logits), dtype=np.float64)))
    prior = np.array([1.0, 0.0], dtype=np.float64)
    w = prior.copy()
    for _ in range(40):
        p = _sigmoid(x @ w)
        wt = np.maximum(p * (1.0 - p), 1e-9)
        h = (x.T * wt) @ x + ridge * np.eye(2)
        g = x.T @ (p - y) + ridge * (w - prior)
        step = np.linalg.solve(h, g)
        w -= step
        if float(np.linalg.norm(step)) < 1e-8:
            break
    if w[0] <= 0.0:
        # Enforce positive slope so calibration never flips ranking order.
        w[0] = 1e-4
    return float(w[0]), float(w[1])


def crossfit_platt_calibration(
    logits: np.ndarray,
    y: np.ndarray,
    game_ids: np.ndarray,
    *,
    folds: int = 5,
    salt: str = 'catan-platt-v1',
) -> dict:
    """Out-of-fold Platt calibration partitioned by SHA-256 hash of ``game_id``.

    Hashing ``game_id`` prevents both within-game leakage and split-modulus singularities
    (e.g. when seeds satisfy ``seed % 20 == 19`` so ``seed % 5`` collapses to one fold).
    """
    z = np.asarray(logits, dtype=np.float64)
    t = np.asarray(y, dtype=np.float64)
    gids = np.asarray(game_ids)
    if not (z.shape == t.shape == gids.shape) or z.ndim != 1 or len(z) == 0:
        raise ValueError('logits, y, and game_ids must be non-empty 1-D arrays of identical length')
    if folds < 2:
        raise ValueError('folds must be >= 2')

    unique_games = list(dict.fromkeys(gids.tolist()))
    fold_of = {}
    for gid in unique_games:
        digest = hashlib.sha256(f'{salt}:{gid}'.encode()).digest()
        fold_of[gid] = int.from_bytes(digest[:4], 'little') % folds
    row_folds = np.array([fold_of[g] for g in gids.tolist()], dtype=np.int64)

    cal_probs = np.empty_like(z)
    params = []
    for f in range(folds):
        val_mask = row_folds == f
        if not val_mask.any():
            continue
        tr_mask = ~val_mask
        if not tr_mask.any():
            raise ValueError('all games hashed into a single fold; increase game count or reduce folds')
        a, b = _fit_platt(z[tr_mask], t[tr_mask])
        cal_probs[val_mask] = _sigmoid(a * z[val_mask] + b)
        params.append({'fold': f, 'slope': a, 'intercept': b})

    raw_probs = _sigmoid(z)
    return {
        'raw_brier': float(np.mean((raw_probs - t) ** 2)),
        'calibrated_brier': float(np.mean((cal_probs - t) ** 2)),
        'raw_nll': _binary_nll(raw_probs, t),
        'calibrated_nll': _binary_nll(cal_probs, t),
        'calibrated_probs': cal_probs,
        'folds': params,
    }


def evaluate_counterfactual_menus(
    menus: list[dict],
    cand_scores: list[list[float]],
    ctrl_scores: list[list[float]],
    *,
    target_kind: str = 'win_rate',
    bootstrap: int = 2000,
    seed: int = 172,
) -> dict:
    """Evaluate paired within-turn counterfactual plan ranking on fixed candidate menus.

    Each menu dict contains:
      - ``game_id``: hashable game/board cluster identifier for whole-game bootstrap
      - ``kinds``: list of candidate action kinds (e.g. ``'end_turn'``, ``'build_city'``, ...)
      - ``ref_rates``: 1-D list of reference playout win rates in ``[0, 1]`` (when
        ``target_kind='win_rate'``) or unbounded finite teacher scores (``target_kind='teacher_score'``).

    Returns paired lift + game-clustered 95% CI/LCB, pairwise concordance, build-vs-end bias
    diagnostics, and median top-2 logit gap ratio (``None`` when controls are tied so strict
    ``json.dumps(..., allow_nan=False)`` receipts remain valid).
    """
    if target_kind not in ('win_rate', 'teacher_score'):
        raise ValueError(f'unsupported target_kind {target_kind!r}; expected "win_rate" or "teacher_score"')
    if not (len(menus) == len(cand_scores) == len(ctrl_scores)) or not menus:
        raise ValueError('menus, cand_scores, and ctrl_scores must be non-empty lists of equal length')

    by_game: dict = defaultdict(lambda: [0, 0.0, 0.0])  # [count, cand_ref_sum, ctrl_ref_sum]
    cand_conc_ok = cand_conc_tot = 0
    ctrl_conc_ok = ctrl_conc_tot = 0
    cand_gaps, ctrl_gaps = [], []
    bias_counts = defaultdict(lambda: [0, 0, 0, 0])  # [eligible, cand_above_end, ctrl_above_end, ref_above_end]

    for menu, cs, ks in zip(menus, cand_scores, ctrl_scores, strict=True):
        kinds = menu['kinds']
        rates = menu['ref_rates']
        m = len(rates)
        if m < 2 or len(kinds) != m or len(cs) != m or len(ks) != m:
            raise ValueError('each menu requires >= 2 candidates with matching kinds, ref_rates, and scores')
        c_arr = np.asarray(cs, dtype=np.float64)
        k_arr = np.asarray(ks, dtype=np.float64)
        r_arr = np.asarray(rates, dtype=np.float64)
        if c_arr.ndim != 1 or k_arr.ndim != 1 or r_arr.ndim != 1:
            raise ValueError('menu scores and ref_rates must be 1-D sequences')
        if not (np.isfinite(c_arr).all() and np.isfinite(k_arr).all() and np.isfinite(r_arr).all()):
            raise ValueError('non-finite menu score or reference rate')
        if target_kind == 'win_rate' and np.any((r_arr < 0.0) | (r_arr > 1.0)):
            raise ValueError('win_rate ref_rates must lie in [0, 1]; use target_kind="teacher_score" for unbounded scores')

        c_pick = int(np.argmax(c_arr))
        k_pick = int(np.argmax(k_arr))
        bucket = by_game[menu['game_id']]
        bucket[0] += 1
        bucket[1] += float(r_arr[c_pick])
        bucket[2] += float(r_arr[k_pick])

        c_top2 = np.sort(c_arr)[-2:]
        k_top2 = np.sort(k_arr)[-2:]
        cand_gaps.append(float(c_top2[1] - c_top2[0]))
        ctrl_gaps.append(float(k_top2[1] - k_top2[0]))

        for i in range(m):
            for j in range(i + 1, m):
                dr = r_arr[i] - r_arr[j]
                if abs(dr) < 1e-12:
                    continue
                cand_conc_tot += 1
                ctrl_conc_tot += 1
                dc = c_arr[i] - c_arr[j]
                dk = k_arr[i] - k_arr[j]
                if dc * dr > 0:
                    cand_conc_ok += 1
                elif dc == 0:
                    cand_conc_ok += 0.5
                if dk * dr > 0:
                    ctrl_conc_ok += 1
                elif dk == 0:
                    ctrl_conc_ok += 0.5

        if 'end_turn' in kinds:
            e_idx = kinds.index('end_turn')
            for action_kind in ('build_city', 'build_settlement', 'buy_development', 'build_road'):
                idxs = [i for i, kd in enumerate(kinds) if kd == action_kind]
                if not idxs:
                    continue
                bc = bias_counts[action_kind]
                bc[0] += 1
                bc[1] += int(max(c_arr[i] for i in idxs) > c_arr[e_idx])
                bc[2] += int(max(k_arr[i] for i in idxs) > k_arr[e_idx])
                bc[3] += int(max(r_arr[i] for i in idxs) > r_arr[e_idx])

    mat = np.array(list(by_game.values()), dtype=np.float64)
    total_menus = float(mat[:, 0].sum())
    cand_mean = float(mat[:, 1].sum() / total_menus)
    ctrl_mean = float(mat[:, 2].sum() / total_menus)
    lift = cand_mean - ctrl_mean

    rng = np.random.default_rng(seed)
    draws = rng.integers(len(mat), size=(bootstrap, len(mat)))
    sampled = mat[draws].sum(axis=1)
    lifts = (sampled[:, 1] - sampled[:, 2]) / sampled[:, 0]
    ci95 = np.quantile(lifts, [0.025, 0.975]).tolist()
    lcb95 = float(np.quantile(lifts, 0.05))

    med_c_gap = float(np.median(cand_gaps))
    med_k_gap = float(np.median(ctrl_gaps))
    gap_ratio = (med_c_gap / med_k_gap) if med_k_gap > 1e-12 else None

    build_vs_end = {
        k: {
            'n': v[0],
            'cand_rate': v[1] / v[0],
            'ctrl_rate': v[2] / v[0],
            'ref_rate': v[3] / v[0],
        }
        for k, v in bias_counts.items()
        if v[0] > 0
    }

    out = {
        'target_kind': target_kind,
        'games': len(mat),
        'menus': int(total_menus),
        'cand_concordance': (cand_conc_ok / cand_conc_tot) if cand_conc_tot else None,
        'ctrl_concordance': (ctrl_conc_ok / ctrl_conc_tot) if ctrl_conc_tot else None,
        'median_top2_gap_cand': med_c_gap,
        'median_top2_gap_ctrl': med_k_gap,
        'top2_gap_ratio': gap_ratio,
        'build_vs_end': build_vs_end,
    }
    if target_kind == 'win_rate':
        out.update({
            'cand_mean_rate': cand_mean,
            'ctrl_mean_rate': ctrl_mean,
            'rate_lift': lift,
            'rate_lift_ci95': [float(ci95[0]), float(ci95[1])],
            'rate_lift_lcb95': lcb95,
        })
    else:
        out.update({
            'cand_mean_score': cand_mean,
            'ctrl_mean_score': ctrl_mean,
            'score_lift': lift,
            'score_lift_ci95': [float(ci95[0]), float(ci95[1])],
            'score_lift_lcb95': lcb95,
        })
    return out


def check_monotonicity_invariants(
    score_fn,
    pairs: list[dict],
    *,
    max_reversal_rate: float = 0.0,
) -> dict:
    """Test interventional monotonicity on controlled ``(before, after, kind)`` pairs.

    Catches observational-residual sign reversals (e.g. negative weight on gaining Longest Road
    or advancing from 8 to 9 VP) before any critic enters an arena screen.
    """
    if not pairs:
        raise ValueError('pairs must be non-empty')
    by_kind = defaultdict(lambda: {'n': 0, 'reversals': 0, 'deltas': []})
    for item in pairs:
        before_s = float(score_fn(item['before']))
        after_s = float(score_fn(item['after']))
        if not (math.isfinite(before_s) and math.isfinite(after_s)):
            raise ValueError('non-finite critic score during monotonicity check')
        delta = after_s - before_s
        min_delta = float(item.get('min_delta', 0.0))
        rec = by_kind[item['kind']]
        rec['n'] += 1
        rec['deltas'].append(delta)
        if delta < min_delta:
            rec['reversals'] += 1

    summary = {}
    total_n = total_rev = 0
    for kind, rec in by_kind.items():
        n = rec['n']
        rev = rec['reversals']
        total_n += n
        total_rev += rev
        summary[kind] = {
            'n': n,
            'reversals': rev,
            'reversal_rate': rev / n,
            'mean_delta': float(np.mean(rec['deltas'])),
            'min_delta': float(np.min(rec['deltas'])),
        }
    overall_rate = total_rev / total_n
    return {
        'total': total_n,
        'reversals': total_rev,
        'reversal_rate': overall_rate,
        'passed': overall_rate <= max_reversal_rate,
        'by_kind': summary,
    }
