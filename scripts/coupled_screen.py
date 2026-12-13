"""Opt-in Split-Stream CRN, Branch-on-First-Divergence coupled screening, Student-t LCB,
and group-sequential conditional-power futility stopping.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random

import numpy as np

from catan_ai.engine import Game
from catan_ai.observation import Observation


class SplitStreamRNG:
    """Drop-in ``random.Random`` proxy with independent deterministic dice and steal streams.

    Prevents a single divergent steal or dev-card draw from permanently desynchronizing all
    subsequent dice rolls between paired Candidate and Control games.
    """

    def __init__(self, seed: int):
        self.seed = int(seed)
        self._dice_rng = random.Random(self.seed * 1000003 + 17)
        self._steal_rng = random.Random(self.seed * 1000003 + 31)
        self._misc_rng = random.Random(self.seed * 1000003 + 53)
        self._dice_tape: list[int] = []
        self._dice_pos = 0
        self._steal_pos = 0

    def clone(self) -> SplitStreamRNG:
        out = SplitStreamRNG(self.seed)
        out._dice_rng.setstate(self._dice_rng.getstate())
        out._steal_rng.setstate(self._steal_rng.getstate())
        out._misc_rng.setstate(self._misc_rng.getstate())
        out._dice_tape = list(self._dice_tape)
        out._dice_pos = self._dice_pos
        out._steal_pos = self._steal_pos
        return out

    def randint(self, a: int, b: int) -> int:
        if a == 1 and b == 6:
            while self._dice_pos >= len(self._dice_tape):
                self._dice_tape.append(self._dice_rng.randint(1, 6))
            val = self._dice_tape[self._dice_pos]
            self._dice_pos += 1
            return val
        return self._misc_rng.randint(a, b)

    def choice(self, seq):
        self._steal_pos += 1
        return self._steal_rng.choice(seq)

    def shuffle(self, seq) -> None:
        self._misc_rng.shuffle(seq)

    def random(self) -> float:
        return self._misc_rng.random()

    def randrange(self, *args) -> int:
        return self._misc_rng.randrange(*args)

    def __deepcopy__(self, memo):
        return self.clone()


def _clone_game_with_split_rng(game: Game, split_rng: SplitStreamRNG) -> tuple[Game, SplitStreamRNG]:
    child = game.clone()
    child_rng = split_rng.clone()
    child.rng = child_rng
    return child, child_rng


def _play_to_end(game: Game, bots: list, *, max_turns: int, trace_hash=None) -> tuple[int | None, int, int, str]:
    steps = 0
    h = hashlib.sha256() if trace_hash is None else trace_hash.copy()
    while game.winner is None and game.turn < max_turns:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        act = bots[s].choose(view, s)
        h.update(json.dumps([s, act], sort_keys=True).encode())
        game.apply(s, act)
        steps += 1
    h.update(json.dumps([game.winner, game.turn]).encode())
    return game.winner, game.turn, steps, h.hexdigest()


def run_coupled_pair(
    seed: int,
    seat: int,
    make_cand,
    make_ctrl,
    make_opp,
    *,
    max_turns: int = 1000,
    split_rng: bool = True,
) -> dict:
    """Play a paired ``(cand, ctrl)`` game at ``seat`` using branch-on-first-divergence coupling.

    Runs the shared prefix ONCE until ``cand`` and ``ctrl`` first disagree on a decision at
    ``seat``. If they never disagree, returns immediately with exact ``diff = 0.0`` and zero
    duplicate continuation work. When ``split_rng=True``, dice remain coupled by roll index
    even after divergent steals or dev-card purchases.
    """
    players = [f'p{i}' for i in range(4)]
    game = Game.new(players, seed)
    rng_proxy = SplitStreamRNG(seed) if split_rng else None
    if rng_proxy is not None:
        game.rng = rng_proxy

    cand_bot = make_cand(seed, seat)
    ctrl_bot = make_ctrl(seed, seat)
    opps_a = [make_opp(seed, i) if i != seat else None for i in range(4)]

    prefix_steps = 0
    prefix_hash = hashlib.sha256()
    opp_prefix_log: list[tuple[int, Observation, dict]] = []
    while game.winner is None and game.turn < max_turns:
        s = game.current
        if s != seat:
            view = Observation.for_policy(game, s, opps_a[s])
            act = opps_a[s].choose(view, s)
            opp_prefix_log.append((s, view, act))
            prefix_hash.update(json.dumps([s, act], sort_keys=True).encode())
            game.apply(s, act)
            prefix_steps += 1
            continue

        view_cand = Observation.for_policy(game, seat, cand_bot)
        view_ctrl = Observation.for_policy(game, seat, ctrl_bot)
        act_cand = cand_bot.choose(view_cand, seat)
        act_ctrl = ctrl_bot.choose(view_ctrl, seat)
        if act_cand == act_ctrl:
            prefix_hash.update(json.dumps([seat, act_cand], sort_keys=True).encode())
            game.apply(seat, act_cand)
            prefix_steps += 1
            continue

        # First divergence: branch cleanly into two independent continuations sharing dice tape.
        # Replay fresh opponent instances through the exact prefix observations and assert identical
        # choices so both arms start with identical opponent RNG/memory without fragile deepcopy.
        if rng_proxy is not None:
            game_ctrl, _ = _clone_game_with_split_rng(game, rng_proxy)
        else:
            game_ctrl = game.clone()
            game_ctrl.rng = copy.deepcopy(game.rng)
        opps_b = [make_opp(seed, i) if i != seat else None for i in range(4)]
        for ps, pview, pact in opp_prefix_log:
            if opps_b[ps].choose(pview, ps) != pact:
                raise RuntimeError(f'non-deterministic opponent at seat {ps} diverged during prefix replay')
        bots_a = [cand_bot if i == seat else opps_a[i] for i in range(4)]
        bots_b = [ctrl_bot if i == seat else opps_b[i] for i in range(4)]

        h_cand = prefix_hash.copy()
        h_ctrl = prefix_hash.copy()
        h_cand.update(json.dumps([seat, act_cand], sort_keys=True).encode())
        h_ctrl.update(json.dumps([seat, act_ctrl], sort_keys=True).encode())
        game.apply(seat, act_cand)
        game_ctrl.apply(seat, act_ctrl)
        w_cand, t_cand, s_cand, sha_cand = _play_to_end(game, bots_a, max_turns=max_turns, trace_hash=h_cand)
        w_ctrl, t_ctrl, s_ctrl, sha_ctrl = _play_to_end(game_ctrl, bots_b, max_turns=max_turns, trace_hash=h_ctrl)
        cand_win = int(w_cand == seat)
        ctrl_win = int(w_ctrl == seat)
        return {
            'seed': seed,
            'seat': seat,
            'diverged': True,
            'prefix_steps': prefix_steps,
            'cand_tail_steps': s_cand + 1,
            'ctrl_tail_steps': s_ctrl + 1,
            'cand_win': cand_win,
            'ctrl_win': ctrl_win,
            'diff': float(cand_win - ctrl_win),
            'cand_turns': t_cand,
            'ctrl_turns': t_ctrl,
            'cand_trace_sha256': sha_cand,
            'ctrl_trace_sha256': sha_ctrl,
        }

    # Identical trajectory through completion: exact zero paired difference with zero duplicate work.
    prefix_hash.update(json.dumps([game.winner, game.turn]).encode())
    same_sha = prefix_hash.hexdigest()
    win = int(game.winner == seat)
    return {
        'seed': seed,
        'seat': seat,
        'diverged': False,
        'prefix_steps': prefix_steps,
        'cand_tail_steps': 0,
        'ctrl_tail_steps': 0,
        'cand_win': win,
        'ctrl_win': win,
        'diff': 0.0,
        'cand_turns': game.turn,
        'ctrl_turns': game.turn,
        'cand_trace_sha256': same_sha,
        'ctrl_trace_sha256': same_sha,
    }


def _normal_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal quantile (error < 1.2e-9)."""
    if not (0.0 < p < 1.0):
        raise ValueError('p must lie in (0, 1)')
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r) + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
    )


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _t_critical_cornish_fisher(df: int, alpha: float) -> float:
    """Accurate Cornish-Fisher approximation to one-sided Student-t critical value (df >= 8)."""
    z = _normal_ppf(1.0 - alpha)
    z2 = z * z
    g1 = (z2 + 1.0) / 4.0
    g2 = (5.0 * z2 * z2 + 16.0 * z2 + 3.0) / 96.0
    g3 = (3.0 * z2 ** 3 + 19.0 * z2 * z2 + 17.0 * z2 - 15.0) / 384.0
    return z * (1.0 + g1 / df + g2 / (df * df) + g3 / (df ** 3))


def student_t_lcb(diffs: np.ndarray, *, alpha: float = 0.05) -> dict[str, float]:
    """One-sided Student-t lower confidence bound on paired cluster differences (no arbitrary SD floor)."""
    x = np.asarray(diffs, dtype=np.float64)
    if x.ndim != 1 or len(x) < 9:
        raise ValueError('student_t_lcb requires at least 9 paired clusters')
    n = len(x)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    t_crit = _t_critical_cornish_fisher(n - 1, alpha)
    return {'n': n, 'mean': mean, 'sd': sd, 'se': se, 't_crit': t_crit, 'lcb': mean - t_crit * se}


def conditional_futility_stop(
    diffs_so_far: np.ndarray,
    total_n: int,
    *,
    min_bar: float = 0.0,
    alt_effect: float = 0.03,
    alpha: float = 0.05,
    futility_power: float = 0.05,
) -> dict:
    """Predeclared conditional-power futility check at an interim look ``n1 < total_n``.

    Computes the probability of clearing the final one-sided ``alpha`` LCB gate (> ``min_bar``)
    if the remaining ``total_n - n1`` clusters have true mean ``alt_effect`` and current SD.
    Stops early for futility when conditional power drops below ``futility_power`` (default 5%).
    """
    x = np.asarray(diffs_so_far, dtype=np.float64)
    n1 = len(x)
    if n1 < 16 or total_n <= n1:
        raise ValueError('require 16 <= len(diffs_so_far) < total_n')
    n2 = total_n - n1
    mean1 = float(x.mean())
    sd = max(float(x.std(ddof=1)), 1e-6)
    z_alpha = _normal_ppf(1.0 - alpha)
    # Final threshold: (n1*mean1 + n2*mean2) / total_n >= min_bar + z_alpha * sd / sqrt(total_n).
    req_total_sum = total_n * (min_bar + z_alpha * sd / math.sqrt(total_n))
    req_mean2 = (req_total_sum - n1 * mean1) / n2
    se2 = sd / math.sqrt(n2)
    cond_power = 1.0 - _normal_cdf((req_mean2 - alt_effect) / se2)
    return {
        'n1': n1,
        'total_n': total_n,
        'mean1': mean1,
        'sd': sd,
        'conditional_power': float(cond_power),
        'stop_for_futility': bool(cond_power < futility_power),
    }
