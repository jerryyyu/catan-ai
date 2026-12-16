"""Exact encoded-row parity, leaf-value parity, and EngineF64 Accelerate tests for serving perf."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from catan_ai import tiles_value as tv
from catan_ai.encoding import encode, encode_world
from catan_ai.engine import BACKEND, Game
from catan_ai.observation import Observation
from catan_ai.openhex_tuned import OpenHexTunedPlanner
from catan_ai.parameter_planner import DEFAULT
from catan_ai.purchase_scoring import deck_prior, purchase_variants
from catan_ai.pv_search import _replay
from catan_ai.value_arms_serving import setup_afterstates


class _SyntheticTilesNet:
    def __init__(self):
        rng = np.random.default_rng(7)
        self.w = rng.normal(0.0, 0.05, size=tv.WIDTH)

    def logits(self, rows):
        arr = np.asarray(rows, dtype=np.float64)
        return arr @ self.w


def test_setup_afterstates_bit_exact_with_deepcopy_reference():
    """Verify fast clone+encode_world setup_afterstates matches deepcopy+Observation bit-for-bit."""
    bot = OpenHexTunedPlanner.__new__(OpenHexTunedPlanner)
    bot.rng = None
    for seed in (1, 17, 42):
        g = Game.new(list('abcd'), seed)
        while g.phase in ('setup_settlement', 'setup_road'):
            seat = g.current
            view = Observation.from_game(g, seat)
            if g.phase == 'setup_settlement':
                legal, got_rows = setup_afterstates(bot, view, seat)
                world = bot._world(view)
                world.setup_index = view.setup_index
                world.pending_setup_vertex = view.pending_setup_vertex
                ref_rows = []
                for action in legal:
                    child = deepcopy(world, {id(world.board): world.board})
                    child.apply(seat, action)
                    ref_rows.append(encode(Observation.from_game(child, seat, include_events=False), child))
                assert len(got_rows) == len(ref_rows) > 0
                for g_row, r_row in zip(got_rows, ref_rows, strict=True):
                    assert g_row == r_row
            g.apply(seat, g.legal_actions(seat)[0])


def test_openhex_tuned_score_sequences_bit_exact_with_encode_world_reference():
    """Verify TurnRootEncoder inside OpenHexTunedPlanner._score_sequences matches encode_world bit-for-bit."""
    net = _SyntheticTilesNet()
    bot = OpenHexTunedPlanner.__new__(OpenHexTunedPlanner)
    bot.net = net
    bot.weights = DEFAULT
    bot.K = 4

    checked = 0
    for seed in (5, 19, 73):
        g = Game.new(list('abcd'), seed)
        for _ in range(90):
            if g.phase == 'finished':
                break
            seat = g.current
            acts = g.legal_actions(seat)
            if g.phase == 'actions' and len(acts) > 1:
                view = Observation.from_game(g, seat)
                seqs = [[]] + [[a] for a in acts if a['type'] in ('build_road', 'build_settlement', 'build_city', 'buy_development', 'bank_trade')][:8]
                if len(seqs) >= 2:
                    base_world = bot._world(view)
                    got = bot._score_sequences(view, seat, seqs, base_world)
                    # Independent reference using full encode_world (no TurnRootEncoder).
                    import math
                    from catan_ai.purchase_scoring import _sigmoid

                    prior, ref_opts, ref_rows = None, [], []
                    for seq in seqs:
                        rep = _replay(base_world.clone() if seq else base_world, seat, seq)
                        if rep is None:
                            continue
                        w, bought = rep
                        if w.winner == seat:
                            ref_opts.append((seq, None))
                            continue
                        if not bought:
                            ref_opts.append((seq, [(1.0, False, len(ref_rows))]))
                            ref_rows.append(encode_world(w, seat))
                        else:
                            if prior is None:
                                prior = deck_prior(view, seat)
                            spec = []
                            for wt, won, x in purchase_variants(w, seat, view, prior=prior):
                                spec.append((wt, True, None) if won else (wt, False, len(ref_rows)))
                                if not won:
                                    ref_rows.append(x)
                            ref_opts.append((seq, spec))
                    ref_logits = [float(v) for v in net.logits(ref_rows)] if ref_rows else []
                    ref_vals = []
                    for _, spec in ref_opts:
                        if spec is None:
                            ref_vals.append(math.inf)
                        elif len(spec) == 1 and spec[0][0] == 1.0 and not spec[0][1]:
                            ref_vals.append(ref_logits[spec[0][2]])
                        else:
                            all_won = all(won for _, won, _ in spec)
                            p = sum(wt * (1.0 if won else _sigmoid(ref_logits[i])) for wt, won, i in spec)
                            ref_vals.append(math.inf if all_won else math.log(max(p, 1e-12) / max(1.0 - p, 1e-12)))
                    assert len(got) == len(ref_vals) >= 1
                    for (_, got_val, _), ref_val in zip(got, ref_vals, strict=True):
                        assert got_val == ref_val
                    checked += 1
            g.apply(seat, acts[0])
    assert checked >= 5


def test_opt_in_engine_f64_matches_numpy_within_1e12(monkeypatch):
    try:
        from catan_ai import _tiles_accel
    except ImportError:
        if BACKEND == 'cython':
            pytest.fail('native Cython build must compile _tiles_accel')
        pytest.skip('optional native _tiles_accel build absent')

    rng = np.random.default_rng(2026)
    d, ffn = tv.D, 256
    shapes = {'tile': (d, 116), 'player': (d, 27), 'glob': (d, 20), 'head': (1, d), 'norm': (d,)}
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}.'
        shapes.update({p + k: s for k, s in {
            'norm1': (d,), 'norm2': (d,), 'self_attn.in_proj': (3 * d, d),
            'self_attn.out_proj': (d, d), 'linear1': (ffn, d), 'linear2': (d, ffn),
        }.items()})
    w = {}
    for key, shape in shapes.items():
        sep = '_' if key.endswith('in_proj') else '.'
        w[key + sep + 'weight'] = rng.normal(1 if len(shape) == 1 else 0, 0.04, shape)
        w[key + sep + 'bias'] = rng.normal(0, 0.02, shape[0])
    rows = rng.normal(size=(32, tv.WIDTH))

    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setattr(tv, '_active_native_accel', lambda: _tiles_accel)

    # Default (use_tiles_accel_f64=False): float64 stays pure NumPy.
    net_default = tv.TilesValueNet.from_arrays(
        w, np.zeros(tv.WIDTH), np.ones(tv.WIDTH), tv.tile_index(), np.zeros((24, d)), dtype='float64',
    )
    assert net_default._native_engine is None
    ref = net_default.logits(rows)

    # Explicit opt-in: use_tiles_accel_f64(True) activates EngineF64 matching float64 NumPy <= 1e-12!
    with tv.use_tiles_accel_f64(True):
        net_f64 = tv.TilesValueNet.from_arrays(
            w, np.zeros(tv.WIDTH), np.ones(tv.WIDTH), tv.tile_index(), np.zeros((24, d)), dtype='float64',
        )
        assert net_f64._native_engine is not None
        got = net_f64.logits(rows)
        got_std = net_f64.forward_standardized(net_f64.standardize(rows))
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(got_std, ref, rtol=0.0, atol=1e-12)
