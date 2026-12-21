"""Tests for tools.openhex.fast_encode (C++17 setup-spot encoder and FastSetupRollouts)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import numpy as np
import pytest

from catan_ai.encoding import encode_world
from catan_ai.engine import Game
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


def test_setup_resolves_custom_build_once_per_choice(tmp_path, monkeypatch):
    from catan_ai.tiles_value import load_tiles_value_net

    game = Game.new(['a', 'b', 'c', 'd'], 42)
    seat = game.current
    view = Observation.from_game(game, seat, include_events=False)

    class Planner:
        setup_net = load_tiles_value_net(CHECKPOINTS / 'value_tiles_va_p1')
        net = load_tiles_value_net(CHECKPOINTS / 'value-t15c')

        def _world(self, _view):
            return game.clone()

    link = tmp_path / 'active'
    first, second = tmp_path / 'first', tmp_path / 'second'
    first.mkdir()
    second.mkdir()
    link.symlink_to(first, target_is_directory=True)
    resolve = Path.resolve
    calls = []

    def track(path, *args, **kwargs):
        if path == link:
            calls.append(path)
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', track)
    kwargs = dict(k_top=4, n_rollouts=2, build_dir=link)
    reference = fe.fast_choose_setup(Planner(), view, seat, **kwargs)
    assert len(calls) > 1
    calls.clear()
    for target in (first, second):
        if target == second:
            link.unlink()
            link.symlink_to(second, target_is_directory=True)
        actual = fe.fast_choose_setup(Planner(), view, seat, resolve_build_once=True, **kwargs)
        assert actual == reference
        assert calls == [link]
        calls.clear()
        fe.verify_build(target)
