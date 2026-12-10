"""Paired-world adaptive refinement, supply-feasible joint hand sampling, and exact-BFS pruning.

Ports three proven search techniques from Shengji into reusable Catan search primitives:

1. ``sample_joint_hands``: supply-feasible joint opponent hand sampler (analog of Shengji's
   Hall-feasibility belief draw). Assigns opponent cards across all hidden seats jointly
   respecting both per-seat exact public card counts and per-resource bank supply <= 19,
   avoiding sequential seat-starvation bias.
2. ``adaptive_refine``: paired-world adaptive contender refinement (Shengji S213 pattern).
   Evaluates all candidates on shared base worlds, computes exact paired standard errors
   against the current leader, stops early when confident, and allocates extra paired world
   batches only to contending candidates within an optional anytime deadline.
3. ``is_dominated_turn_step``: pre-clone canonical dominance filter for turn-exact BFS that
   prunes immediate inverse bank-trade cycles (e.g. A->B then B->A) and duplicate reverse
   bank-trade loops without excluding any optimal reachable afterstate.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Sequence

from .engine import RESOURCES, Resource


def sample_joint_hands(
    rng,
    estimates: dict[int, dict[Resource, float]] | Sequence[dict[Resource, float]],
    counts: Sequence[int],
    seat: int,
    supply: dict[Resource, int],
) -> dict[int, dict[Resource, int]]:
    """Jointly sample opponent hands respecting exact per-seat ``counts`` and bank ``supply``.

    Unlike greedy seat-by-seat sampling (which can exhaust supply for later seats),
    cards are drawn in shuffled seat-slot order across all hidden seats while tracking
    remaining supply so every seat receives its exact public count whenever total supply
    >= total hidden cards. Raises ``ValueError`` if total supply is smaller than total
    requested opponent cards.
    """
    opp_seats = [s for s in range(len(counts)) if s != seat]
    total_needed = sum(int(counts[s]) for s in opp_seats)
    rem_supply = {r: max(0, int(supply[r])) for r in RESOURCES}
    total_supply = sum(rem_supply.values())
    if total_needed > total_supply:
        raise ValueError(f'hidden opponent card total ({total_needed}) exceeds remaining supply ({total_supply})')

    hands = {s: {r: 0 for r in RESOURCES} for s in opp_seats}
    if total_needed == 0:
        return hands

    # Residual desired weights per seat so each drawn card reduces that seat's remaining
    # expectation smoothly while keeping seat order symmetric via shuffled card slots.
    rem_est = {
        s: {r: max(0.0, float(estimates[s][r])) for r in RESOURCES}
        for s in opp_seats
    }
    slots = [s for s in opp_seats for _ in range(int(counts[s]))]
    rng.shuffle(slots)

    for s in slots:
        est_s = rem_est[s]
        weights = [est_s[r] if rem_supply[r] > 0 else 0.0 for r in RESOURCES]
        if sum(weights) <= 0.0:
            # Fall back to proportional remaining supply (guaranteed > 0 since total_needed <= total_supply).
            weights = [float(rem_supply[r]) for r in RESOURCES]
        picked = rng.choices(RESOURCES, weights)[0]
        hands[s][picked] += 1
        rem_supply[picked] -= 1
        est_s[picked] = max(0.0, est_s[picked] - 1.0)
    return hands


def _paired_mean_se(leader_vals: list[float], cand_vals: list[float]) -> tuple[float, float]:
    """Paired difference mean (leader - cand) and standard error across shared worlds."""
    n = min(len(leader_vals), len(cand_vals))
    if n == 0:
        return 0.0, math.inf
    diffs = [leader_vals[i] - cand_vals[i] for i in range(n)]
    mean = sum(diffs) / n
    if n == 1:
        return mean, math.inf
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return mean, math.sqrt(var / n)


def adaptive_refine(
    candidates: Sequence[int],
    eval_batch_fn: Callable[[Sequence[int], int, int], dict[int, list[float]]],
    *,
    base_worlds: int = 16,
    batch_worlds: int = 16,
    max_worlds: int = 128,
    margin_z: float = 2.0,
    contender_z: float = 2.5,
    max_contenders: int = 4,
    deadline: float | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Paired-world adaptive contender refinement (Shengji S213 pattern).

    ``eval_batch_fn(active_candidates, world_offset, n_worlds)`` must evaluate every
    candidate in ``active_candidates`` on the **same** ``n_worlds`` worlds indexed
    ``world_offset .. world_offset + n_worlds - 1`` and return
    ``{candidate_id: [score_w0, score_w1, ...]}``.

    Returns a dict with ``choice``, ``means``, ``worlds_evaluated``, ``rounds``,
    ``stopped_early``, and ``contenders``.
    """
    cand_list = list(candidates)
    if not cand_list:
        raise ValueError('adaptive_refine requires at least one candidate')
    if base_worlds <= 0 or batch_worlds <= 0 or max_worlds <= 0:
        raise ValueError(
            f'world budgets must be positive (base_worlds={base_worlds}, '
            f'batch_worlds={batch_worlds}, max_worlds={max_worlds})'
        )
    if max_contenders < 2:
        raise ValueError(f'max_contenders must be >= 2, got {max_contenders}')
    if len(cand_list) == 1:
        return {
            'choice': cand_list[0],
            'means': {cand_list[0]: 0.0},
            'worlds_evaluated': {cand_list[0]: 0},
            'rounds': 0,
            'stopped_early': True,
            'contenders': list(cand_list),
        }

    scores: dict[int, list[float]] = {c: [] for c in cand_list}
    active = list(cand_list)
    world_offset = 0
    rounds = 0
    stopped_early = False

    def _run_round(pool: Sequence[int], n_w: int) -> None:
        nonlocal world_offset, rounds
        batch = eval_batch_fn(pool, world_offset, n_w)
        for c in pool:
            vals = batch[c]
            if len(vals) != n_w:
                raise ValueError(f'candidate {c} returned {len(vals)} world scores, expected {n_w}')
            scores[c].extend(vals)
        world_offset += n_w
        rounds += 1

    # Base paired batch over all candidates.
    first_w = min(base_worlds, max_worlds)
    _run_round(active, first_w)

    while world_offset < max_worlds:
        if deadline is not None and clock() >= deadline:
            break
        # Rank currently active candidates by mean over their shared worlds.
        ranked = sorted(active, key=lambda c: (-sum(scores[c]) / len(scores[c]), cand_list.index(c)))
        leader = ranked[0]
        # Compute paired gap & SE against leader for every other active candidate.
        contenders = [leader]
        confident = True
        all_zero_var = True
        for c in ranked[1:]:
            gap, se = _paired_mean_se(scores[leader], scores[c])
            if se > 0.0:
                all_zero_var = False
            if not (gap > 0.0 and se < math.inf and gap >= margin_z * se):
                confident = False
            if gap <= contender_z * se or se == math.inf:
                contenders.append(c)
        if confident or len(contenders) <= 1:
            stopped_early = True
            active = [leader]
            break
        if all_zero_var:
            # Exact zero-variance tie across all shared worlds; further identical worlds cannot separate.
            stopped_early = True
            active = contenders[:max_contenders]
            break
        active = contenders[:max_contenders]
        step_w = min(batch_worlds, max_worlds - world_offset)
        if step_w <= 0:
            break
        _run_round(active, step_w)

    # Final pick: among candidates in the final active set, pick highest mean (ties by original order).
    choice = max(active, key=lambda c: (sum(scores[c]) / len(scores[c]), -cand_list.index(c)))
    return {
        'choice': choice,
        'means': {c: (sum(v) / len(v) if v else 0.0) for c, v in scores.items()},
        'worlds_evaluated': {c: len(v) for c, v in scores.items()},
        'rounds': rounds,
        'stopped_early': stopped_early,
        'contenders': list(active),
    }


def is_dominated_turn_step(seq: Sequence[dict], action: dict) -> bool:
    """Return True if appending ``action`` to own-turn ``seq`` is strictly dominated.

    Prunes bank-trade cycles within a constant-rate segment of the turn (since the most
    recent ``build_settlement``, which could unlock a 2:1 or 3:1 port and lower rates).
    Without an intervening port settlement, every bank trade rate stays >= 2:1 and fixed,
    so re-selling a resource already received from the bank or buying back a resource
    already sold to the bank strictly wastes cards.
    """
    if action.get('type') != 'bank_trade' or not seq:
        return False
    give = action['give']
    receive = action['receive']
    for prev in reversed(seq):
        kind = prev.get('type')
        if kind == 'build_settlement':
            break
        if kind != 'bank_trade':
            continue
        if prev['receive'] == give or prev['give'] == receive:
            return True
    return False
