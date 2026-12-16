"""Tests for tools.openhex.fast_encode (C++17 direct-to-f32/f64 encoder, delta patchers, setup/trade accelerators)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import numpy as np
import pytest

from catan_ai.encoding import encode_world
from catan_ai.engine import RESOURCES, Game
from catan_ai.hybrid_serving import CHECKPOINTS
from catan_ai.observation import Observation
from tools.openhex import fast_encode as fe


def _ref_spot_row(game, seat: int, vertex: int) -> list[float]:
    """Reference implementation matching value_placement.spot_row."""
    player = game.players[seat]
    granted = []
    if game.setup_index >= 4:
        for res in game.board._vertex_tiles[vertex]:
            if game.bank[res] > 0:
                granted.append(res)
    player.settlements.add(vertex)
    for res in granted:
        player.resources[res] += 1
    try:
        return encode_world(game, seat)
    finally:
        player.settlements.discard(vertex)
        for res in granted:
            player.resources[res] -= 1


def _play_random_steps(seed: int, steps: int) -> Game:
    game = Game.new(['a', 'b', 'c', 'd'], seed)
    rng = random.Random(seed)
    for _ in range(steps):
        if game.winner is not None:
            break
        seat = game.current
        legal = game.legal_actions(seat)
        game.apply(seat, rng.choice(legal))
    return game


def test_reproducible_binary_sha(tmp_path: Path):
    r1 = fe.build(tmp_path / 'b1')
    r2 = fe.build(tmp_path / 'b2')
    assert r1['binary_sha256'] == r2['binary_sha256']
    assert r1['cpp_sha256'] == r2['cpp_sha256']
    assert fe.verify_build(tmp_path / 'b1')['binary_sha256'] == r1['binary_sha256']


def test_concurrent_first_build_no_race(tmp_path: Path):
    target = tmp_path / 'race'
    with ThreadPoolExecutor(max_workers=4) as pool:
        receipts = list(pool.map(lambda _: fe.ensure_built(target), range(4)))
    assert len({r['binary_sha256'] for r in receipts}) == 1


def test_tampered_binary_rejected(tmp_path: Path):
    target = tmp_path / 'tamper'
    fe.build(target)
    binary = target / fe.BINARY_NAME
    binary.unlink()
    binary.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='sha256 mismatch'):
        fe.verify_build(target)


def test_encode_world_bit_exact_across_game_phases(tmp_path: Path):
    build_dir = tmp_path / 'build'
    for seed in (7, 42, 101):
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        rng = random.Random(seed)
        checked = 0
        for step in range(260):
            if game.winner is not None:
                break
            if step in (0, 5, 10, 15, 40, 100, 180, 250):
                for seat in range(4):
                    ref = np.asarray(encode_world(game, seat), dtype=np.float64)
                    got64 = fe.encode_world_array(game, seat, dtype=np.float64, build_dir=build_dir)
                    got32 = fe.encode_world_array(game, seat, dtype=np.float32, build_dir=build_dir)
                    assert np.array_equal(got64, ref), f'seed={seed} step={step} seat={seat} f64 diff'
                    assert np.array_equal(got32, ref.astype(np.float32)), f'seed={seed} step={step} seat={seat} f32 diff'
                    checked += 1
            seat = game.current
            game.apply(seat, rng.choice(game.legal_actions(seat)))
        assert checked >= 16

    # Also check fractional card-counted opponent hands (exercises Neumaier bank csum).
    game = _play_random_steps(99, 120)
    opp_hands = {
        s: {r: 0.13 * (s + 1) + 0.37 * (i + 1) for i, r in enumerate(RESOURCES)}
        for s in range(4)
    }
    for seat in range(4):
        ref = np.asarray(encode_world(game, seat, opp_hands=opp_hands), dtype=np.float64)
        got = fe.encode_world_array(game, seat, dtype=np.float64, opp_hands=opp_hands, build_dir=build_dir)
        assert np.array_equal(got, ref)


def test_encode_setup_spots_bit_exact_round1_and_round2(tmp_path: Path):
    build_dir = tmp_path / 'build'
    for seed in (11, 42):
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        rng = random.Random(seed)
        checked_phases = 0
        while game.phase in ('setup_settlement', 'setup_road'):
            seat = game.current
            legal = game.legal_actions(seat)
            if game.phase == 'setup_settlement':
                verts = [a['vertex'] for a in legal]
                ref = np.asarray([_ref_spot_row(game, seat, v) for v in verts], dtype=np.float64)
                got64 = fe.encode_setup_spots(game, seat, verts, dtype=np.float64, build_dir=build_dir)
                got32 = fe.encode_setup_spots(game, seat, verts, dtype=np.float32, build_dir=build_dir)
                assert np.array_equal(got64, ref)
                assert np.array_equal(got32, ref.astype(np.float32))
                checked_phases += 1
            game.apply(seat, rng.choice(legal))
        assert checked_phases == 8


def test_encode_trade_offers_bit_exact_with_fractional_hands(tmp_path: Path):
    build_dir = tmp_path / 'build'
    game = _play_random_steps(55, 110)
    seat = 0
    # Give seat 0 a rich hand and opponents fractional counted hands.
    for r in RESOURCES:
        game.players[seat].resources[r] = 3
    for s in (1, 2, 3):
        for i, r in enumerate(RESOURCES):
            game.players[s].resources[r] = 1.25 + 0.17 * s + 0.09 * i

    cands = [
        ({RESOURCES[0]: 1}, RESOURCES[1], 1),
        ({RESOURCES[0]: 2}, RESOURCES[4], 2),
        ({RESOURCES[1]: 1, RESOURCES[2]: 1}, RESOURCES[3], 3),
        ({RESOURCES[4]: 1}, RESOURCES[0], 2),
    ]
    ref_offer = []
    ref_rec = []
    for give, get_r, rec in cands:
        child = game.clone()
        me, other = child.players[seat].resources, child.players[rec].resources
        for r, k in give.items():
            me[r] -= k
            other[r] += k
        me[get_r] += 1
        other[get_r] -= 1
        ref_offer.append(encode_world(child, seat))
        ref_rec.append(encode_world(child, rec))

    got_offer, base_rows = fe.encode_trade_offers(
        game, seat, cands, perspective='offer', dtype=np.float64, build_dir=build_dir,
    )
    got_rec, _ = fe.encode_trade_offers(
        game, seat, cands, perspective='recipient', dtype=np.float64, base_rows=base_rows, build_dir=build_dir,
    )
    assert np.array_equal(got_offer, np.asarray(ref_offer, dtype=np.float64))
    assert np.array_equal(got_rec, np.asarray(ref_rec, dtype=np.float64))


def test_fast_to_ranked_exact_parity_and_pruning(tmp_path: Path):
    build_dir = tmp_path / 'build'
    game = _play_random_steps(33, 95)
    seat = game.current
    for r in RESOURCES:
        game.players[seat].resources[r] = 2
    for s in range(4):
        if s != seat:
            for r in RESOURCES:
                game.players[s].resources[r] = 1.5
    view = Observation.from_game(game, seat, include_events=False)

    # Deterministic synthetic linear value net so test runs in CI without checkpoints.
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.2, size=fe.TOTAL_SIZE).astype(np.float64)

    class DummyNet:
        dtype = np.float64

        def __init__(self):
            self.rows_scored = 0

        def logits(self, rows):
            arr = np.asarray(rows, dtype=np.float64)
            self.rows_scored += int(arr.shape[0])
            return arr @ w

    class DummyPlanner:
        def __init__(self, world):
            self._w = world
            self.net = DummyNet()

        def _world(self, _view):
            return self._w.clone()

        def _logits(self, rows):
            return self.net.logits(rows)

        @staticmethod
        def _gives(hand):
            from catan_ai.openhex_tuned import OpenHexTunedPlanner
            return OpenHexTunedPlanner._gives(hand)

    # Reference 1-stage to_ranked matching value_heuristics_r16.to_ranked
    ref_planner = DummyPlanner(game)
    g_ref = ref_planner._world(view)
    hand = g_ref.players[seat].resources
    cands = []
    for give in ref_planner._gives(hand):
        for get in RESOURCES:
            if get in give:
                continue
            for rec in range(4):
                if rec == seat or g_ref.players[rec].resources[get] < 1:
                    continue
                child = g_ref.clone()
                me, other = child.players[seat].resources, child.players[rec].resources
                for r, k in give.items():
                    me[r] -= k
                    other[r] += k
                me[get] += 1
                other[get] -= 1
                cands.append((give, get, rec, child))
    recs = sorted({c[2] for c in cands})
    pairs = [(g_ref, seat)] + [(g_ref, r) for r in recs]
    for _, _, rec, child in cands:
        pairs += [(child, seat), (child, rec)]
    p = [fe._sigmoid(float(v)) for v in ref_planner._logits([encode_world(gw, gs) for gw, gs in pairs])]
    base_us, base_rec = p[0], dict(zip(recs, p[1:1 + len(recs)]))
    best, order = {}, []
    for i, (give, get, rec, _) in enumerate(cands):
        ours = p[1 + len(recs) + 2 * i] - base_us
        theirs = p[2 + len(recs) + 2 * i] - base_rec[rec]
        key = (tuple(sorted((r.value, k) for r, k in give.items())), get.value)
        if key not in best:
            order.append(key)
            best[key] = None
        if ours > 0.0 and theirs <= ours and (best[key] is None or ours > best[key][0]):
            best[key] = (ours, {'type': 'offer_trade', 'recipient': rec,
                                'give': {r.value: k for r, k in give.items()}, 'receive': {get.value: 1}})
    ref_out = [best[k] for k in order if best[k] is not None]
    ref_out.sort(key=lambda t: -t[0])

    fast_planner = DummyPlanner(game)
    fast_out = fe.fast_to_ranked(fast_planner, view, seat, build_dir=build_dir)
    assert len(fast_out) == len(ref_out)
    for (fs, fa), (rs, ra) in zip(fast_out, ref_out):
        assert fa == ra
        assert abs(fs - rs) < 1e-12
    assert fast_planner.net.rows_scored < ref_planner.net.rows_scored


def test_malformed_inputs_rejected_before_native_dispatch(tmp_path: Path):
    build_dir = tmp_path / 'spy'
    game = Game.new(['a', 'b', 'c', 'd'], 0)
    table = fe.board_table(game.board, build_dir=build_dir)
    calls = 0
    orig_spots = table._lib.fast_encode_setup_spots

    def spy_spots(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_spots(*args, **kwargs)

    saved_lib = table._lib
    table._lib = type('SpyLib', (), {
        'fast_encode_setup_spots': staticmethod(spy_spots),
        'fast_encode_world_one': saved_lib.fast_encode_world_one,
        'fast_encode_destroy_board': saved_lib.fast_encode_destroy_board,
    })()
    try:
        with pytest.raises(ValueError):
            fe.encode_setup_spots(game, 4, [0], build_dir=build_dir)
        with pytest.raises(ValueError):
            fe.encode_setup_spots(game, 0, [], build_dir=build_dir)
        with pytest.raises(ValueError):
            fe.encode_setup_spots(game, 0, [54], build_dir=build_dir)
        with pytest.raises(ValueError):
            fe.encode_setup_spots(game, 0, [-1], build_dir=build_dir)
        with pytest.raises(ValueError):
            fe.encode_setup_spots(game, 0, [0.5], build_dir=build_dir)
        assert calls == 0
    finally:
        table._lib = saved_lib


def test_fast_setup_rollouts_cache_scoping_perspectives_support_net_and_board(tmp_path: Path):
    build_dir = tmp_path / 'cache_scope'

    class LinearSetupNet:
        dtype = np.float64

        def __init__(self, seed: int, sha: str | None = None):
            self.w = np.random.default_rng(seed).normal(0.0, 0.25, size=fe.TOTAL_SIZE).astype(np.float64)
            self.meta = {'npz_sha256': sha} if sha is not None else {}

        def logits(self, rows):
            return np.asarray(rows, dtype=np.float64) @ self.w

    class Planner:
        def __init__(self, net):
            self.setup_net = net

    game_a = Game.new(['a', 'b', 'c', 'd'], 42)
    game_b = Game.new(['a', 'b', 'c', 'd'], 99)
    net1 = LinearSetupNet(1)
    net2 = LinearSetupNet(2)
    p1 = Planner(net1)
    p2 = Planner(net2)

    # Uncached references for game_a (acting seat 0 -> 54 moves; opponent perspective -> top-M moves).
    ref_s0_legal, ref_s0_logits = fe.FastSetupRollouts(p1, seat=0, m_support=12, build_dir=build_dir)._settle([game_a])[0]
    ref_opp12_legal, ref_opp12_logits = fe.FastSetupRollouts(p1, seat=1, m_support=12, build_dir=build_dir)._settle([game_a])[0]
    ref_opp6_legal, ref_opp6_logits = fe.FastSetupRollouts(p1, seat=1, m_support=6, build_dir=build_dir)._settle([game_a])[0]
    ref_net2_legal, ref_net2_logits = fe.FastSetupRollouts(p2, seat=0, m_support=12, build_dir=build_dir)._settle([game_a])[0]
    ref_gb_legal, ref_gb_logits = fe.FastSetupRollouts(p1, seat=0, m_support=12, build_dir=build_dir)._settle([game_b])[0]
    assert len(ref_s0_legal) == 54
    assert len(ref_opp12_legal) == 12
    assert len(ref_opp6_legal) == 6

    # Order 1: opponent (seat=1, m=12) populates shared cache first, then acting seat (seat=0) queries same game.
    shared1: dict = {}
    got_opp12 = fe.FastSetupRollouts(p1, seat=1, m_support=12, persistent_cache=shared1, build_dir=build_dir)._settle([game_a])[0]
    got_s0 = fe.FastSetupRollouts(p1, seat=0, m_support=12, persistent_cache=shared1, build_dir=build_dir)._settle([game_a])[0]
    assert got_opp12 == (ref_opp12_legal, ref_opp12_logits)
    assert got_s0 == (ref_s0_legal, ref_s0_logits)
    assert len(got_s0[0]) == 54

    # Support change (m_support=6) on same shared cache must return 6 moves, not 12 or 54.
    got_opp6 = fe.FastSetupRollouts(p1, seat=1, m_support=6, persistent_cache=shared1, build_dir=build_dir)._settle([game_a])[0]
    assert got_opp6 == (ref_opp6_legal, ref_opp6_logits)

    # Order 2: acting seat (seat=0) populates shared cache first, then opponent (seat=1) queries same game.
    shared2: dict = {}
    got_s0_b = fe.FastSetupRollouts(p1, seat=0, m_support=12, persistent_cache=shared2, build_dir=build_dir)._settle([game_a])[0]
    got_opp12_b = fe.FastSetupRollouts(p1, seat=1, m_support=12, persistent_cache=shared2, build_dir=build_dir)._settle([game_a])[0]
    assert got_s0_b == (ref_s0_legal, ref_s0_logits)
    assert got_opp12_b == (ref_opp12_legal, ref_opp12_logits)

    # Different setup_net on same shared cache must not reuse net1's logits.
    got_net2 = fe.FastSetupRollouts(p2, seat=0, m_support=12, persistent_cache=shared1, build_dir=build_dir)._settle([game_a])[0]
    assert got_net2 == (ref_net2_legal, ref_net2_logits)
    assert got_net2[1] != ref_s0_logits

    # Different board content on same shared cache must not collide.
    got_gb = fe.FastSetupRollouts(p1, seat=0, m_support=12, persistent_cache=shared1, build_dir=build_dir)._settle([game_b])[0]
    assert got_gb == (ref_gb_legal, ref_gb_logits)
    assert got_gb[1] != ref_s0_logits


@pytest.mark.skipif(
    not (CHECKPOINTS / 'value_tiles_va_p1.npz').exists() or not (CHECKPOINTS / 'value-t15c.npz').exists(),
    reason='local P1 or t15c checkpoints not present',
)
def test_fast_choose_setup_persistent_cache_reduces_p1_rows(tmp_path: Path):
    from catan_ai.tiles_value import load_tiles_value_net

    build_dir = tmp_path / 'setup'
    p1 = load_tiles_value_net(CHECKPOINTS / 'value_tiles_va_p1')
    t15c = load_tiles_value_net(CHECKPOINTS / 'value-t15c')

    class SetupPlanner:
        def __init__(self, w):
            self._w = w
            self.setup_net = p1
            self.net = t15c

        def _world(self, _view):
            return self._w.clone()

    game = Game.new(['a', 'b', 'c', 'd'], 42)
    cache: dict = {}
    # Step 0: seat 0 places 1st settlement; then seat 0 places 1st road with same persistent cache!
    seat = game.current
    v0 = Observation.from_game(game, seat, include_events=False)
    act0, diag0 = fe.fast_choose_setup(
        SetupPlanner(game), v0, seat, k_top=4, n_rollouts=2, persistent_cache=cache, build_dir=build_dir,
    )
    assert act0['type'] == 'build_settlement'
    assert diag0['p1_rows'] > 0
    game.apply(seat, act0)
    v1 = Observation.from_game(game, seat, include_events=False)
    act1_cached, diag1_cached = fe.fast_choose_setup(
        SetupPlanner(game), v1, seat, k_top=4, n_rollouts=2, persistent_cache=cache, build_dir=build_dir,
    )
    act1_fresh, diag1_fresh = fe.fast_choose_setup(
        SetupPlanner(game), v1, seat, k_top=4, n_rollouts=2, persistent_cache=None, build_dir=build_dir,
    )
    assert act1_cached == act1_fresh
    assert diag1_cached['scores'] == diag1_fresh['scores']
    assert diag1_cached['p1_rows'] < diag1_fresh['p1_rows']
