"""Tests for Unified v2 features, 12-fold board symmetries, decoupled architecture, and fast MPS recipe."""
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
from catan_ai.encoding import encode  # noqa: E402
from catan_ai.engine import Game, RESOURCES, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import CARDS, GLOBAL, graph_features  # noqa: E402
from scripts.joint_cache import pack, unpack  # noqa: E402
from scripts.joint_inputs import BoardEncoder, joint_inputs  # noqa: E402
from scripts.t13_policy_data import board_layout  # noqa: E402
from scripts.unified_v2_features import (  # noqa: E402
    EDGE_DIM,
    GLOBAL_DIM,
    HEX_DIM,
    PLAYER_DIM,
    VERTEX_DIM,
    apply_symmetry_v2,
    board_symmetries_v2,
    graph_features_v2,
    history_tokens_v2,
    upgrade_cached_graph_v2,
)
from scripts.unified_v2_train import (  # noqa: E402
    ReservoirShuffleBuffer,
    bucket_width,
    compute_td_lambda_targets,
    compute_vp_margins,
)


def _sample_midgame(seed: int = 17):
    g = Game.new(list('abcd'), seed)
    # Complete setup deterministically.
    while g.phase in ('setup_settlement', 'setup_road'):
        s = g.current
        act = g.legal_actions(s)[0]
        g.apply(s, act)
    # Advance a few actions so robber, roads, settlements, hands, and events are populated.
    for _ in range(20):
        if g.phase == 'finished':
            break
        s = g.current
        acts = g.legal_actions(s)
        g.apply(s, acts[0])
    return g


def test_v2_features_shapes_and_hidden_info_boundary():
    g = _sample_midgame(42)
    seat = g.current
    view1 = Observation.from_game(g, seat)
    f1 = graph_features_v2(view1)
    assert f1['hex'].shape == (19, HEX_DIM)
    assert f1['vertex'].shape == (54, VERTEX_DIM)
    assert f1['edge'].shape == (72, EDGE_DIM)
    assert f1['player'].shape == (4, PLAYER_DIM)
    assert f1['global'].shape == (GLOBAL_DIM,)
    # Post-setup setup_index is always canonicalized to 0.0.
    assert f1['global'][12] == 0.0

    # Swap opponent private resource composition (preserving total counts) -> features MUST be identical.
    g2 = g.clone()
    opp = (seat + 1) % 4
    total_opp = sum(g2.players[opp].resources.values())
    g2.players[opp].resources = {r: (total_opp if r == Resource.ORE else 0) for r in RESOURCES}
    view2 = Observation.from_game(g2, seat)
    f2 = graph_features_v2(view2)
    for k in f1:
        np.testing.assert_array_equal(f1[k], f2[k])


def test_v2_features_match_encoding_v2_production_and_longest_road():
    g = _sample_midgame(99)
    # Give players extra roads and a city so longest_road, ports, and income are nontrivial.
    for s in range(4):
        p = g.players[s]
        if p.settlements:
            v = next(iter(p.settlements))
            p.settlements.remove(v)
            p.cities.add(v)
    seat = g.current
    view = Observation.from_game(g, seat)
    enc = encode(view, g)
    fv2 = graph_features_v2(view, opp_hands=[p.resources for p in g.players])

    # Verify per-player longest_road, award holders, and unblocked income match encoding.py!
    p0_off = 19 * 8 + 54 * 14 + 72 * 4
    for k in range(4):
        pb = p0_off + k * 27
        assert np.isclose(fv2['player'][k, 8], enc[pb + 4], atol=1e-6)   # longest_road / 15
        assert np.isclose(fv2['player'][k, 9], enc[pb + 5], atol=1e-6)   # lr_holder == s
        assert np.isclose(fv2['player'][k, 10], enc[pb + 6], atol=1e-6)  # la_holder == s
        for ri in range(5):
            assert np.isclose(fv2['player'][k, 14 + ri], enc[pb + 15 + ri], atol=1e-6)  # income / 30
        assert np.isclose(fv2['player'][k, 30], enc[pb + 26], atol=1e-6)  # open_sites / 10


def _playable_dev_counts(view) -> tuple[int, int, int, int]:
    actor = view.players[view.seat]
    counts = [0, 0, 0, 0]
    for card, bought_turn in zip(actor.development, actor.development_turns, strict=True):
        if card != 'victory_point' and bought_turn < view.turn:
            counts[CARDS.index(card)] += 1
    return tuple(counts)


def _replay_views(seed: int) -> list[Observation]:
    game = Game.new(list('abcd'), seed)
    bot = HeuristicBot(random.Random(seed))
    views = []
    for _ in range(3000):
        if game.winner is not None:
            return views
        seat = game.current
        view = Observation.from_game(game, seat)
        views.append(view)
        game.apply(seat, bot.choose(view, seat))
    raise AssertionError(f'seed {seed} did not finish within 3000 steps')


def test_upgrade_cached_graph_v2_fail_closed_and_full_game_feature_parity():
    views = _replay_views(172)
    assert len(views) > 100

    # 1. Fail-closed validation when side metadata or cache_compatible is omitted or inconsistent.
    v0 = views[0]
    raw0 = np.asarray(graph_features(v0), dtype=np.float32)
    with pytest.raises(ValueError, match='cache_compatible=True'):
        upgrade_cached_graph_v2(raw0, v0.board)
    with pytest.raises(ValueError, match='side metadata'):
        upgrade_cached_graph_v2(raw0, v0.board, cache_compatible=True, seat=v0.seat)
    with pytest.raises(ValueError, match='opp_hands'):
        graph_features_v2(v0, opp_hands=[{} for _ in range(4)], cache_compatible=True)
    with pytest.raises(ValueError, match='longest_road_holder'):
        upgrade_cached_graph_v2(
            raw0,
            v0.board,
            seat=v0.seat,
            longest_road_holder=v0.seat,
            largest_army_holder=None,
            playable_dev=(0, 0, 0, 0),
        )
    with pytest.raises(ValueError, match='exceeds held count'):
        upgrade_cached_graph_v2(
            raw0,
            v0.board,
            seat=v0.seat,
            longest_road_holder=v0.longest_road_holder,
            largest_army_holder=v0.largest_army_holder,
            playable_dev=(1, 0, 0, 0),
        )

    # 2. Full-replay bit-identical parity across ALL columns in both modes.
    saw_opp_lr = saw_opp_la = saw_same_turn_dev = False
    seats_seen = set()
    for view in views:
        seats_seen.add(view.seat)
        if view.longest_road_holder is not None and view.longest_road_holder != view.seat:
            saw_opp_lr = True
        if view.largest_army_holder is not None and view.largest_army_holder != view.seat:
            saw_opp_la = True
        actor = view.players[view.seat]
        if any(c != 'victory_point' and t == view.turn for c, t in zip(actor.development, actor.development_turns, strict=True)):
            saw_same_turn_dev = True

        raw = np.asarray(graph_features(view), dtype=np.float32)

        # Path A: shared cache_compatible=True mode matches live bit-identically on every column.
        up_compat = upgrade_cached_graph_v2(raw, view.board, cache_compatible=True)
        live_compat = graph_features_v2(view, cache_compatible=True)
        for key in live_compat:
            np.testing.assert_array_equal(up_compat[key], live_compat[key])

        # Path B: full v2 mode with explicit side metadata matches live bit-identically on every column.
        up_full = upgrade_cached_graph_v2(
            raw,
            view.board,
            seat=view.seat,
            longest_road_holder=view.longest_road_holder,
            largest_army_holder=view.largest_army_holder,
            playable_dev=_playable_dev_counts(view),
        )
        live_full = graph_features_v2(view)
        for key in live_full:
            np.testing.assert_array_equal(up_full[key], live_full[key])

    assert seats_seen == {0, 1, 2, 3}
    assert saw_opp_lr and saw_opp_la and saw_same_turn_dev


def test_history_v2_relativizes_seats_and_collapses_discards():
    events = [
        {'seat': 1, 'action': {'type': 'discard', 'resource': 'brick'}},
        {'seat': 1, 'action': {'type': 'discard', 'resource': 'ore'}},
        {'seat': 2, 'action': {'type': 'steal', 'victim': 3}},
    ]
    h_seat0 = history_tokens_v2(events, seat=0, length=8)
    # Consecutive discards from seat 1 collapsed into 1 event -> 2 total non-pad rows.
    assert int((h_seat0[:, 1] != 0).sum()) == 2
    # Rotating all seats by +1 and changing observer from 0 -> 1 gives IDENTICAL history!
    rotated = [
        {'seat': 2, 'action': {'type': 'discard', 'resource': 'brick'}},
        {'seat': 3, 'action': {'type': 'steal', 'victim': 0}},
    ]
    h_seat1 = history_tokens_v2(rotated, seat=1, length=8)
    np.testing.assert_array_equal(h_seat0, h_seat1)


def test_12_fold_board_symmetries_preserve_incidence_and_bijection():
    g = _sample_midgame(7)
    syms = board_symmetries_v2(g.board)
    assert len(syms) == 12
    # All 12 vertex permutations must be distinct bijections.
    seen = {tuple(s['vertex_map'].tolist()) for s in syms}
    assert len(seen) == 12
    tile_sets = [set(t.vertices) for t in g.board.tiles]
    for s in syms:
        tmap, vmap = s['hex_map'], s['vertex_map']
        for t, verts in enumerate(tile_sets):
            mapped_verts = {int(vmap[v]) for v in verts}
            assert mapped_verts == tile_sets[int(tmap[t])]

    # Applying symmetry and verifying round-trip on features + actions + history.
    view = Observation.from_game(g, g.current)
    feats = graph_features_v2(view)
    hist = history_tokens_v2(view.events, view.seat, g.board)
    acts = np.array([[19 + 3, 2, 0, 0, 0, 0, *([0] * 10)]], dtype=np.int64)
    f_sym, h_sym, a_sym = apply_symmetry_v2(feats, syms[1], history=hist, actions=acts)
    assert f_sym['hex'].shape == feats['hex'].shape
    assert int(a_sym[0, 0]) == 19 + int(syms[1]['vertex_map'][3])
    assert h_sym.shape == hist.shape


def test_reservoir_shuffle_td_lambda_and_vp_margins():
    # Reservoir buffer mixes items across many games.
    items = [(game_id, step) for game_id in range(200) for step in range(10)]
    buf = ReservoirShuffleBuffer(capacity=512, seed=7)
    batches = list(buf.push_and_sample(items, batch_size=64))
    assert sum(len(b) for b in batches) == len(items)
    # First batch must draw from many distinct games (not just ~6 games).
    distinct_games = len({g_id for g_id, _ in batches[0]})
    assert distinct_games >= 30

    # TD(lambda) boundary conditions: lam=1 -> exact terminal winner; lam=0 -> 1-step bootstrap.
    probs = np.array([[0.25, 0.25, 0.25, 0.25], [0.1, 0.7, 0.1, 0.1], [0.05, 0.85, 0.05, 0.05]], dtype=np.float32)
    t_mc = compute_td_lambda_targets(probs, winner=1, lam=1.0)
    np.testing.assert_allclose(t_mc, [[0, 1, 0, 0]] * 3)
    t_td0 = compute_td_lambda_targets(probs, winner=1, lam=0.0)
    np.testing.assert_allclose(t_td0[0], probs[1])
    np.testing.assert_allclose(t_td0[1], probs[2])
    np.testing.assert_allclose(t_td0[2], [0, 1, 0, 0])

    # VP margins in actor-relative order.
    margins = compute_vp_margins(np.array([10, 8, 6, 5]), seat=1)
    np.testing.assert_allclose(margins, [-0.2, -0.4, -0.5, 0.2], atol=1e-6)
    assert bucket_width(13) == 16
    assert bucket_width(150) == 256


def test_unified_v2_model_decoupled_gradients_and_fast_step():
    torch = pytest.importorskip('torch')
    from scripts.train_recipe import ModelEMA, make_fast_optimizer
    from scripts.unified_v2_model import UnifiedV2Model
    from scripts.unified_v2_train import collate_v2_batch, relative_ranking_loss, train_step_v2

    torch.manual_seed(0)
    g = _sample_midgame(31)
    layout = board_layout()
    model = UnifiedV2Model(layout, d_model=64, shared_layers=1, branch_layers=1, n_heads=4, dropout=0.1)

    rows = []
    for i in range(6):
        seat = i % 4
        view = Observation.from_game(g, seat)
        rows.append({
            'feats': graph_features_v2(view),
            'history': history_tokens_v2(view.events, seat, g.board),
            'actions': np.array([[GLOBAL, 1, 0, 0, 0, 0, *([0] * 10)], [19, 2, 0, 0, 0, 0, *([0] * 10)]], dtype=np.int64),
            'policy': 0 if i % 2 == 0 else -100,
            'value': (2 - seat) % 4,
            'is_end_turn': i < 4,
            'placement_value': (2 - seat) % 4 if i == 0 else -100,
            'belief': np.ones((3, 5), dtype=np.float32),
            'vp_margin': compute_vp_margins(np.array([5, 6, 10, 4]), seat),
        })

    batch, targets = collate_v2_batch(rows, bucket_actions=True)
    assert batch['actions'].shape == (6, 8, 16)

    # Verify policy-only gradient produces ZERO gradient on value_layers (branch isolation!).
    model.zero_grad(set_to_none=True)
    out = model(batch['feats'], batch['history'], batch['actions'], batch['legal_mask'])
    assert out['value'].shape == (6, 4)
    assert out['vp_margin'].shape == (6, 4)
    assert out['placement_value'].shape == (6, 4)
    assert out['policy'].shape == (6, 8)
    assert out['belief'].shape == (6, 3, 5)
    out['policy'][0, 0].backward()
    for p in model.value_layers.parameters():
        assert p.grad is None
    for p in model.value_head.parameters():
        assert p.grad is None

    # Verify relative ranking loss is zero when shifted by a constant per decision.
    pred = torch.tensor([[1.2, 0.5, -0.3], [0.4, 0.8, 0.0]])
    targ = torch.tensor([[2.2, 1.5, 0.7], [-0.6, -0.2, 99.0]])
    mask = torch.tensor([[True, True, True], [True, True, False]])
    assert float(relative_ranking_loss(pred, targ, mask)) == pytest.approx(0.0, abs=1e-6)

    # Verify exact 12-fold board-symmetry invariance on value & equivariance on policy!
    model.eval()
    syms = board_symmetries_v2(g.board)
    view0 = Observation.from_game(g, g.current)
    f0 = graph_features_v2(view0)
    h0 = history_tokens_v2(view0.events, view0.seat, g.board)
    a0 = np.array([[19 + 5, 2, 0, 0, 0, 0, *([0] * 10)], [GLOBAL, 1, 0, 0, 0, 0, *([0] * 10)]], dtype=np.int64)
    f1, h1, a1 = apply_symmetry_v2(f0, syms[3], history=h0, actions=a0)
    b0, _ = collate_v2_batch([{'feats': f0, 'history': h0, 'actions': a0}], bucket_actions=False)
    b1, _ = collate_v2_batch([{'feats': f1, 'history': h1, 'actions': a1}], bucket_actions=False)
    with torch.no_grad():
        o0 = model(b0['feats'], b0['history'], b0['actions'], b0['legal_mask'])
        o1 = model(b1['feats'], b1['history'], b1['actions'], b1['legal_mask'])
    torch.testing.assert_close(o0['value'], o1['value'], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(o0['policy'], o1['policy'], atol=1e-5, rtol=1e-5)
    model.train()

    # Verify fast training step works on MPS (if available) or CPU with bf16 + decoupled AdamW + EMA.
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = model.to(device)
    opt, sched, _ = make_fast_optimizer(
        torch, model, optimizer='adamw', lr=1e-3, weight_decay=0.05, steps=10,
        schedule='cosine', warmup_fraction=0.2, decoupled=True, fused=(device == 'mps'),
    )
    ema = ModelEMA(torch, model, decay=0.99)
    total, parts = train_step_v2(
        model, opt, batch, targets, device=device, bf16=(device == 'mps'),
        grad_clip=1.0, scheduler=sched, ema=ema,
    )
    assert torch.isfinite(total)
    for k in ('policy', 'value', 'vp_margin', 'placement_value', 'belief'):
        assert torch.isfinite(parts[k])


def test_soft_only_handoffs_mixed_batches_and_strict_end_turn_guard():
    """Verify Codex #413 HOLD: soft-only rows keep full gradient, mixed batches are order-invariant,
    and strict_end_turn_value fails closed if is_end_turn is absent."""
    torch = pytest.importorskip('torch')
    from scripts.unified_v2_train import collate_v2_batch, unified_v2_losses

    g = _sample_midgame(19)
    view = Observation.from_game(g, g.current)
    feats = graph_features_v2(view)

    # 1. Exact soft-only handoff reproduction: value defaults to -100, is_end_turn=True, soft=[.7,.1,.1,.1].
    soft_row = {
        'feats': feats,
        'is_end_turn': True,
        'value_soft': np.array([0.7, 0.1, 0.1, 0.1], dtype=np.float32),
    }
    _, t_soft = collate_v2_batch([soft_row], bucket_actions=False)
    v_logits = torch.zeros((1, 4), dtype=torch.float32, requires_grad=True)
    _, parts = unified_v2_losses({'value': v_logits}, t_soft, strict_end_turn_value=True)
    assert float(parts['value'].detach()) == pytest.approx(np.log(4.0), abs=1e-5)
    parts['value'].backward()
    torch.testing.assert_close(v_logits.grad[0], torch.tensor([-0.45, 0.15, 0.15, 0.15]), atol=1e-5, rtol=1e-5)

    # 2. Mixed batches (soft-only + hard-only + partial vp_margin) are identical in both permutations!
    hard_row = {
        'feats': feats,
        'is_end_turn': True,
        'value': 2,
        'vp_margin': np.array([-0.2, -0.4, 0.2, -0.5], dtype=np.float32),
    }
    _, t_ab = collate_v2_batch([soft_row, hard_row], bucket_actions=False)
    _, t_ba = collate_v2_batch([hard_row, soft_row], bucket_actions=False)
    out_ab = {
        'value': torch.tensor([[0.2, -0.1, 0.0, 0.3], [-0.2, 0.1, 0.5, -0.4]]),
        'vp_margin': torch.tensor([[0.0, 0.0, 0.0, 0.0], [0.1, -0.2, 0.3, -0.1]]),
    }
    out_ba = {k: v.flip(0) for k, v in out_ab.items()}
    tot_ab, parts_ab = unified_v2_losses(out_ab, t_ab, strict_end_turn_value=True)
    tot_ba, parts_ba = unified_v2_losses(out_ba, t_ba, strict_end_turn_value=True)
    assert float(tot_ab) == pytest.approx(float(tot_ba), abs=1e-6)
    assert float(parts_ab['value']) == pytest.approx(float(parts_ba['value']), abs=1e-6)
    assert float(parts_ab['vp_margin']) == pytest.approx(float(parts_ba['vp_margin']), abs=1e-6)

    # 3. Missing is_end_turn fails closed when strict_end_turn_value=True.
    with pytest.raises(ValueError, match='is_end_turn'):
        unified_v2_losses({'value': torch.zeros((1, 4))}, {'value': torch.tensor([0])}, strict_end_turn_value=True)


def test_full_game_cache_live_model_logits_and_exact_picks_across_seeds():
    """Verify bit-exact features, matching logits on all five heads, and zero choice flips
    through BoardEncoder + joint_cache pack/unpack across seeds 172, 173, and 174."""
    torch = pytest.importorskip('torch')
    from scripts.unified_v2_model import UnifiedV2Model
    from scripts.unified_v2_train import collate_v2_batch

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(172)
        model = UnifiedV2Model(
            board_layout(), d_model=64, shared_layers=1, branch_layers=1, n_heads=4, dropout=0.0,
        ).eval()

    def _flush(batch_rows: list[dict], mode_name: str, seed_val: int) -> int:
        batch, _ = collate_v2_batch(batch_rows, bucket_actions=False)
        with torch.inference_mode():
            out = model(**batch)
        for head_name, tensor in out.items():
            assert torch.isfinite(tensor).all(), f'nonfinite {head_name}'
            torch.testing.assert_close(tensor[0::2], tensor[1::2], atol=2e-5, rtol=2e-5)
        picks = out['policy'].argmax(dim=-1)
        assert batch['legal_mask'].gather(1, picks[:, None]).all()
        assert torch.equal(picks[0::2], picks[1::2]), f'policy pick flip in mode={mode_name} seed={seed_val}'
        nonforced = int((batch['legal_mask'][0::2].sum(1) > 1).sum())
        batch_rows.clear()
        return nonforced

    for mode in ('cache_compatible', 'explicit_metadata'):
        total_nonforced = 0
        for seed in (172, 173, 174):
            views = _replay_views(seed)
            encoder = BoardEncoder()
            packed = unpack(pack([(joint_inputs(v, encoder=encoder), {}) for v in views]))
            rows = []

            for i, view in enumerate(views):
                raw_graph = packed['graph'][i]
                start, end = packed['offsets'][i:i + 2]
                saved_actions = packed['actions'][start:end]
                live_actions = joint_inputs(view)['actions']
                if mode == 'cache_compatible':
                    live_feats = graph_features_v2(view, cache_compatible=True)
                    cached_feats = upgrade_cached_graph_v2(raw_graph, view.board, cache_compatible=True)
                else:
                    live_feats = graph_features_v2(view)
                    cached_feats = upgrade_cached_graph_v2(
                        raw_graph,
                        view.board,
                        seat=view.seat,
                        longest_road_holder=view.longest_road_holder,
                        largest_army_holder=view.largest_army_holder,
                        playable_dev=_playable_dev_counts(view),
                    )
                for key in live_feats:
                    np.testing.assert_array_equal(live_feats[key], cached_feats[key])
                history = history_tokens_v2(view.events, view.seat, view.board)
                rows.append({'feats': live_feats, 'actions': live_actions, 'history': history})
                rows.append({'feats': cached_feats, 'actions': saved_actions, 'history': history})
                if len(rows) == 64:
                    total_nonforced += _flush(rows, mode, seed)
            if rows:
                total_nonforced += _flush(rows, mode, seed)
        assert total_nonforced >= 900
