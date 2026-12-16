"""Tests for counterfactual value evaluation, Murphy Brier decomposition, within-VP AUC,
game-hashed Platt calibration, and interventional monotonicity invariants.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.counterfactual_value_eval import (  # noqa: E402
    check_monotonicity_invariants,
    crossfit_platt_calibration,
    evaluate_counterfactual_menus,
    murphy_brier_decomposition,
    stratified_vp_auc,
)


def test_murphy_brier_identity_and_calibration_vs_discrimination_trap():
    """Reproduce the #369 failure mode: worse discrimination masked by better base-rate calibration."""
    rng = np.random.default_rng(7)
    n = 4000
    vp = rng.integers(5, 10, size=n)
    # True signal depends on VP plus an intra-VP board quality latent q.
    q = rng.normal(0.0, 1.0, size=n)
    true_logit = 0.6 * (vp - 7) + 1.1 * q
    true_p = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.random(n) < true_p).astype(np.int64)

    # Critic A (like T12s on Greedy): strong intra-VP discrimination, but shifted -0.45 logit bias.
    logit_a = true_logit - 0.45
    prob_a = 1.0 / (1.0 + np.exp(-logit_a))
    # Critic B (like weak Unified): well-calibrated mean, but noisy on intra-VP board quality q.
    noise_b = rng.normal(0.0, 1.0, size=n)
    logit_b = 0.6 * (vp - 7) + 0.45 * q + 0.75 * noise_b
    prob_b = 1.0 / (1.0 + np.exp(-logit_b))

    ma = murphy_brier_decomposition(prob_a, y, n_bins=10)
    mb = murphy_brier_decomposition(prob_b, y, n_bins=10)
    # Exact Murphy identity on binned probabilities.
    assert ma['brier_binned'] == pytest.approx(ma['reliability'] - ma['resolution'] + ma['uncertainty'], abs=1e-12)
    assert mb['brier_binned'] == pytest.approx(mb['reliability'] - mb['resolution'] + mb['uncertainty'], abs=1e-12)
    # Critic A has higher reliability penalty (calibration bias) YET much higher resolution & within-VP AUC!
    assert ma['reliability'] > mb['reliability']
    assert ma['resolution'] > mb['resolution']

    sa = stratified_vp_auc(logit_a, y, vp)
    sb = stratified_vp_auc(logit_b, y, vp)
    assert sa['weighted_within_vp_auc'] > sb['weighted_within_vp_auc'] + 0.05

    # Cross-fitted game-hash Platt scaling recovers Critic A's calibration and exposes its true lead!
    # Use seeds with seed % 20 == 19 (all congruent mod 5) to verify hash-folding never hits a singularity.
    game_ids = np.array([10000 + 20 * (i // 20) + 19 for i in range(n)])
    ca = crossfit_platt_calibration(logit_a, y, game_ids, folds=5)
    cb = crossfit_platt_calibration(logit_b, y, game_ids, folds=5)
    assert len(ca['folds']) == 5
    assert ca['calibrated_brier'] < ca['raw_brier'] - 0.004
    assert ca['calibrated_brier'] < cb['calibrated_brier'] - 0.01


def test_counterfactual_menu_evaluator_and_logit_gap_ratio():
    menus = []
    cand_scores = []
    ctrl_scores = []
    for g in range(60):
        # Menu where building a city truly beats ending turn, and building a road is intermediate.
        menus.append({
            'game_id': g,
            'kinds': ['end_turn', 'build_road', 'build_city'],
            'ref_rates': [0.22, 0.30, 0.45],
        })
        # Candidate ranks city > road > end_turn with 2x sharper logit scale.
        cand_scores.append([0.0, 0.4, 1.0])
        # Control under-ranks city on half the games (unspent-hand bias).
        if g % 2 == 0:
            ctrl_scores.append([0.6, 0.2, 0.3])
        else:
            ctrl_scores.append([0.0, 0.2, 0.5])

    res = evaluate_counterfactual_menus(menus, cand_scores, ctrl_scores, bootstrap=500, seed=11)
    assert res['games'] == 60
    assert res['menus'] == 60
    assert res['rate_lift'] > 0.08
    assert res['rate_lift_lcb95'] > 0.05
    assert res['cand_concordance'] == pytest.approx(1.0)
    assert res['ctrl_concordance'] < 0.8
    assert res['build_vs_end']['build_city']['cand_rate'] == pytest.approx(1.0)
    assert res['build_vs_end']['build_city']['ctrl_rate'] == pytest.approx(0.5)
    # Candidate top-2 gap is 0.6 vs control 0.3 -> ratio 2.0.
    assert res['top2_gap_ratio'] == pytest.approx(2.0)


def test_monotonicity_invariants_catch_negative_longest_road_residual():
    """Catch observational residual regressions like w[longest_road]=-0.300 before arena screens."""
    pairs = [
        {'kind': 'gain_longest_road', 'before': {'vp': 7, 'lr': 0}, 'after': {'vp': 9, 'lr': 1}},
        {'kind': 'advance_8_to_9', 'before': {'vp': 8, 'lr': 0}, 'after': {'vp': 9, 'lr': 0}},
    ]

    # Healthy monotonic critic passes.
    good = check_monotonicity_invariants(lambda s: 0.5 * s['vp'] + 0.1 * s['lr'], pairs)
    assert good['passed'] is True
    assert good['reversals'] == 0

    # Observational residual with negative longest_road & 9-VP penalty fails closed!
    bad = check_monotonicity_invariants(
        lambda s: 0.1 * s['vp'] - 0.30 * s['lr'] - (0.15 if s['vp'] >= 9 else 0.0),
        pairs,
    )
    assert bad['passed'] is False
    assert bad['by_kind']['gain_longest_road']['reversals'] == 1
    assert bad['by_kind']['advance_8_to_9']['reversals'] == 1


def test_tied_controls_strict_json_and_out_of_range_win_rates():
    """Verify Codex #414 HOLD: tied controls yield null ratio (allow_nan=False safe),
    win_rate validates [0, 1], and teacher_score is explicitly separated."""
    import json

    menus = [{'game_id': g, 'kinds': ['end_turn', 'build_city'], 'ref_rates': [0.2, 0.8]} for g in range(10)]
    cand = [[0.0, 1.0] for _ in range(10)]
    tied_ctrl = [[0.0, 0.0] for _ in range(10)]
    res = evaluate_counterfactual_menus(menus, cand, tied_ctrl, bootstrap=200, seed=3)
    assert res['target_kind'] == 'win_rate'
    assert res['top2_gap_ratio'] is None
    # Must serialize cleanly under strict JSON (allow_nan=False).
    dumped = json.dumps(res, allow_nan=False)
    assert '"top2_gap_ratio": null' in dumped

    # Out-of-range win_rate [0, 2] fails closed!
    bad_menus = [{'game_id': 0, 'kinds': ['end_turn', 'build_city'], 'ref_rates': [0.0, 2.0]}]
    with pytest.raises(ValueError, match='\\[0, 1\\]'):
        evaluate_counterfactual_menus(bad_menus, [[0.0, 1.0]], [[0.0, 0.0]], target_kind='win_rate')

    # Unbounded teacher scores require explicit target_kind='teacher_score' and omit win-rate keys.
    teacher_res = evaluate_counterfactual_menus(
        bad_menus, [[0.0, 1.0]], [[0.0, 0.0]], target_kind='teacher_score', bootstrap=100, seed=5,
    )
    assert teacher_res['target_kind'] == 'teacher_score'
    assert 'score_lift' in teacher_res
    assert 'rate_lift' not in teacher_res
    json.dumps(teacher_res, allow_nan=False)
