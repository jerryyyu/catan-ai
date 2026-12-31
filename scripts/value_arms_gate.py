"""Offline gate for one value-arms arm (experiments/value-arms.json ``gate``).

Every arm, against the served reference on the same rows (game-clustered bootstrap, 1,000 resamples, seed 31,
one-sided 1st-percentile bound = Bonferroni over 5 arms at .05):

1. original test (value-v2-100k test split): AUC(new) - AUC(ref) lower bound > -0.005;
2. on-policy test (value-v2-tiles test split): lower bound > -0.005;
3. cross-eval on runs/pv2-test-v2: new pick - served >= reference pick - served - 0.002, new receipt eligible,
   both receipts bound to this tree's cross_eval_arch.py, their models and the recomputed corpus;
4. t7/t8/t9: on-policy lower bound > 0;  s1/s2: city_ranked_above_end_by_model <= 0.80.

Reported: AUC, log loss, ECE10 per test set; the end-now diagnostic on endnow-v1 test rows when that root is
complete. Anything missing leaves ``pass`` null; a smoke run never passes.

Optional ``gate`` keys (value-t15c.json): ``reported_tests`` names test roots scored against the reference and
reported, never gated; ``control`` = {``arm``, ``declaration``, ``tests``: {root: bar}} also pairs the arm against
a matched control arm's full checkpoint (``runs/<its out_dir>/<arm>.pt``, trained under that declaration, its
training roots checked as here) on each named test root, each a ``control_<root>_auc`` check (lower bound > bar).
``compare`` = {``arm``, ``declaration``, ``tests``: [root], ``receipt``} (value-t17w.json) pairs the arm against
another arm's full checkpoint on the same rows, reported only and never a check; while that checkpoint does not
exist the receipt records ``compare: {status: pending}``. A warm-started arm (``init_from``) must record the
declaration's pinned init sha256 (``init_from_sha256``) or the gate refuses it.

    value_arms_gate.py --arm t9 --runs runs --xeval runs/value-arms-v1/t9-xeval.json \\
        --reference-xeval runs/value-arms-v1/reference-xeval.json --pv2-data runs/pv2-test-v2 --out runs/value-arms-v1/t9-gate.json
"""
from pathlib import Path
import random

import numpy as np

from scripts import arch_bakeoff as ab

ROOT = Path(__file__).resolve().parents[1]
RESAMPLES, BOOT_SEED, PCT = 1000, 31, .01


def _auc_with_multiplicity(rank, size, positive, negative, total_pos, total_neg):
    """Mann-Whitney AUC on resampled rows, with half credit for each tied pair."""
    if not total_pos or not total_neg:
        return None
    pos = np.bincount(rank[0], weights=positive, minlength=size)
    neg = np.bincount(rank[1], weights=negative, minlength=size)
    concordant = (pos * (np.cumsum(neg) - neg / 2)).sum()
    return float(concordant / (total_pos * total_neg))


def paired_auc(p_new, p_ref, y, games, pct=PCT, seed=BOOT_SEED):
    ids, game_index = np.unique(games, return_inverse=True)
    game_index = game_index.ravel()
    game_slots = range(len(ids))
    positive = np.asarray(y) > 0
    negative = ~positive

    # Score order is invariant across the bootstrap. Count sampled copies of
    # each tied score instead of concatenating and sorting duplicate rows.
    tables = []
    for scores in (p_new, p_ref):
        unique, rank = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
        rank = rank.ravel()
        tables.append(((rank[positive], rank[negative]), len(unique)))

    rng = random.Random(seed)
    diffs = []
    for _ in range(RESAMPLES):
        counts = np.bincount([rng.choice(game_slots) for _ in game_slots], minlength=len(ids))
        weights = counts[game_index]
        pos_weights, neg_weights = weights[positive], weights[negative]
        total_pos, total_neg = int(pos_weights.sum()), int(neg_weights.sum())
        aucs = [_auc_with_multiplicity(rank, size, pos_weights, neg_weights, total_pos, total_neg)
                for rank, size in tables]
        diffs.append(aucs[0] - aucs[1])
    diffs.sort()
    a_new, a_ref = ab.fast_auc(p_new, y), ab.fast_auc(p_ref, y)
    return {'auc_new': a_new, 'auc_ref': a_ref, 'diff': a_new - a_ref, 'lcb_1pct': diffs[int(PCT * RESAMPLES)], 'lcb': diffs[int(pct * RESAMPLES)], 'lcb_pct': pct,
            'log_loss_new': ab.log_loss(p_new, y), 'log_loss_ref': ab.log_loss(p_ref, y),
            'ece10_new': ab.ece(p_new, y), 'ece10_ref': ab.ece(p_ref, y), 'rows': len(y), 'games': len(ids)}
