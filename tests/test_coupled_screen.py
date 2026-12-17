"""Tests for S0 opt-in setup/expansion capture, post-setup canonicalization, SplitStreamRNG CRN,
branch-on-first-divergence coupled screens, Student-t LCB, and conditional-power futility stopping.
"""
from __future__ import annotations

from pathlib import Path
import random
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.bots import HeuristicBot  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import GLOBAL, PHASES, graph_features  # noqa: E402
from scripts.coupled_screen import (  # noqa: E402
    SplitStreamRNG,
    conditional_futility_stop,
    run_coupled_pair,
    student_t_lcb,
)
from scripts.s0_recorder import canonical_post_setup_graph, search_record  # noqa: E402


def test_split_stream_rng_preserves_dice_coupling_across_steals():
    r1 = SplitStreamRNG(12345)
    r2 = SplitStreamRNG(12345)
    # Branch 1 performs 5 extra steals and random draws; dice rolls MUST stay 100% identical!
    for _ in range(5):
        r1.choice(['brick', 'ore', 'wool'])
        r1.random()
    rolls1 = [r1.randint(1, 6) for _ in range(40)]
    rolls2 = [r2.randint(1, 6) for _ in range(40)]
    assert rolls1 == rolls2


def test_coupled_pair_identical_policies_skip_duplicate_simulation():
    res = run_coupled_pair(
        seed=7,
        seat=0,
        make_cand=lambda s, seat: HeuristicBot(random.Random(s * 17 + seat + 1)),
        make_ctrl=lambda s, seat: HeuristicBot(random.Random(s * 17 + seat + 1)),
        make_opp=lambda s, seat: HeuristicBot(random.Random(s * 17 + seat + 1)),
        max_turns=80,
    )
    assert res['diverged'] is False
    assert res['diff'] == 0.0
    assert res['cand_tail_steps'] == 0
    assert res['ctrl_tail_steps'] == 0
    assert res['prefix_steps'] > 0


def test_coupled_pair_divergent_policies_branch_cleanly():
    class _LastActionBot(HeuristicBot):
        def choose(self, view, seat):
            acts = view.legal_actions(seat)
            return acts[-1] if len(acts) > 1 else acts[0]

    res = run_coupled_pair(
        seed=19,
        seat=1,
        make_cand=lambda s, seat: _LastActionBot(random.Random(s * 17 + seat + 1)),
        make_ctrl=lambda s, seat: HeuristicBot(random.Random(s * 17 + seat + 1)),
        make_opp=lambda s, seat: HeuristicBot(random.Random(s * 17 + seat + 1)),
        max_turns=80,
    )
    assert res['diverged'] is True
    assert res['cand_tail_steps'] >= 1
    assert res['ctrl_tail_steps'] >= 1
    assert res['diff'] in (-1.0, 0.0, 1.0)


def test_student_t_lcb_and_futility_stopping():
    rng = np.random.default_rng(11)
    # Clearly positive lift -> LCB > 0, no futility stop.
    pos = rng.normal(0.05, 0.20, size=256)
    res_pos = student_t_lcb(pos, alpha=0.05)
    assert res_pos['lcb'] > 0.01
    fut_pos = conditional_futility_stop(pos[:128], total_n=512, min_bar=0.0, alt_effect=0.03)
    assert fut_pos['stop_for_futility'] is False
    assert fut_pos['conditional_power'] > 0.8

    # Strongly negative interim signal at 50% look -> stops cleanly for futility.
    neg = rng.normal(-0.08, 0.20, size=256)
    fut_neg = conditional_futility_stop(neg, total_n=512, min_bar=0.0, alt_effect=0.03, futility_power=0.05)
    assert fut_neg['stop_for_futility'] is True
    assert fut_neg['conditional_power'] < 0.05


def test_s0_canonical_post_setup_graph_and_opt_in_setup_expansion_capture():
    g = Game.new(list('abcd'), 3)
    # During setup, setup_index/8 is preserved!
    while g.phase in ('setup_settlement', 'setup_road'):
        s = g.current
        v_setup = Observation.from_game(g, s)
        raw_setup = np.asarray(graph_features(v_setup), dtype=np.float32)
        canon_setup = canonical_post_setup_graph(raw_setup)
        assert canon_setup[GLOBAL, 11] == pytest.approx(raw_setup[GLOBAL, 11])
        g.apply(s, g.legal_actions(s)[0])
    # Post-setup, native graph has setup_index/8 == 1.0 -> canonicalized to 0.0!
    v_post = Observation.from_game(g, g.current)
    raw_post = np.asarray(graph_features(v_post), dtype=np.float32)
    assert raw_post[GLOBAL, 11] == pytest.approx(1.0)
    assert raw_post[GLOBAL, PHASES.index('setup_settlement')] == 0.0
    canon_post = canonical_post_setup_graph(raw_post)
    assert canon_post[GLOBAL, 11] == 0.0

    # Opt-in setup_scores capture emits 'searched' on setup_settlement, while default stays 'skipped'.
    g2 = Game.new(list('abcd'), 5)
    v2 = Observation.from_game(g2, g2.current)
    legal = tuple(v2.actions)
    logits = [float(i) * 0.01 for i in range(len(legal))]
    best = len(legal) - 1
    cap = {
        'picks': [], 'argmax': [], 'expansion': None,
        'expansion_scored': None, 'setup_scores': (legal, logits, best),
    }
    kind_def, src_def, rec_def = search_record(cap, v2, legal[best], {}, capture_extra=False)
    assert (kind_def, src_def) == ('skipped', 'setup_net')
    assert rec_def['plans'] == []

    kind_ext, src_ext, rec_ext = search_record(cap, v2, legal[best], {}, capture_extra=True)
    assert kind_ext == 'searched' and src_ext == 'setup_net'
    assert len(rec_ext['plans']) == len(legal)
    assert rec_ext['chosen'] == best
    assert rec_ext['scores'][best] == pytest.approx(logits[best])


def test_coupled_pair_exact_swap_symmetry_with_stateful_random_opponents():
    """Verify Codex #416 HOLD: swapping candidate and control preserves exact tail steps,
    outcomes, and opponent call counts with stateful random opponents (seed=1, seat=1, 15 turns)."""
    class _LastLegalBot:
        def choose(self, view, seat):
            acts = view.legal_actions(seat)
            return acts[-1]

    class _RandomLegalBot:
        def __init__(self, seed_val):
            self.rng = random.Random(seed_val)
            self.calls = 0

        def choose(self, view, seat):
            self.calls += 1
            acts = view.legal_actions(seat)
            return self.rng.choice(acts)

    def make_last(s, seat):
        return _LastLegalBot()

    for split_rng in (True, False):
        opp_calls_ab = [0]
        opp_calls_ba = [0]

        def make_opp_counted(counter):
            def _factory(s, seat):
                bot = _RandomLegalBot(s * 17 + seat + 1)
                orig = bot.choose

                def _wrapped(view, st):
                    counter[0] += 1
                    return orig(view, st)

                bot.choose = _wrapped
                return bot

            return _factory

        def make_rand(s, seat):
            return _RandomLegalBot(s * 17 + seat + 1)

        r_ab = run_coupled_pair(
            seed=1, seat=1, make_cand=make_last, make_ctrl=make_rand,
            make_opp=make_opp_counted(opp_calls_ab), max_turns=15, split_rng=split_rng,
        )
        r_ba = run_coupled_pair(
            seed=1, seat=1, make_cand=make_rand, make_ctrl=make_last,
            make_opp=make_opp_counted(opp_calls_ba), max_turns=15, split_rng=split_rng,
        )
        assert r_ab['diverged'] is True and r_ba['diverged'] is True
        assert r_ab['prefix_steps'] == r_ba['prefix_steps']
        assert r_ab['cand_tail_steps'] == r_ba['ctrl_tail_steps']
        assert r_ab['ctrl_tail_steps'] == r_ba['cand_tail_steps']
        assert r_ab['cand_turns'] == r_ba['ctrl_turns']
        assert r_ab['ctrl_turns'] == r_ba['cand_turns']
        assert r_ab['cand_win'] == r_ba['ctrl_win']
        assert r_ab['ctrl_win'] == r_ba['cand_win']
        assert r_ab['diff'] == -r_ba['diff']
        assert r_ab['cand_trace_sha256'] == r_ba['ctrl_trace_sha256']
        assert r_ab['ctrl_trace_sha256'] == r_ba['cand_trace_sha256']
        assert opp_calls_ab[0] == opp_calls_ba[0] > 0
