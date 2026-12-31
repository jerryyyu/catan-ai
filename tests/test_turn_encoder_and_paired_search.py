"""Parity and invariant tests for TurnRootEncoder, sample_joint_hands, adaptive_refine, and BFS pruning."""
import json

import pytest

from catan_ai.bots import make_policy
from catan_ai.encoding import CARDS, RESOURCES, encode_world, encode_world_purchase_variants
from catan_ai.engine import Game
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.turn_encoder import TurnRootEncoder


@pytest.fixture(autouse=True)
def _temp_parameter_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'planner_parameter.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def test_turn_root_encoder_handles_opponent_road_split_and_purchase_variants():
    g = Game.new(['a', 'b', 'c', 'd'], 99)
    # Construct a 6-edge chain for seat 0 whose midpoint can be settled by seat 1.
    chain_verts = None
    for start in range(len(g.board.vertices)):
        path = [start]
        ok = True
        for _ in range(6):
            nxt = next((n for n in g.board.neighbors[path[-1]] if n not in path), None)
            if nxt is None:
                ok = False
                break
            path.append(nxt)
        if ok and any(n not in path for n in g.board.neighbors[path[3]]):
            chain_verts = path
            break
    assert chain_verts is not None
    g.phase = 'actions'
    g.current = 1
    g.players[0].roads = {tuple(sorted((chain_verts[i], chain_verts[i + 1]))) for i in range(6)}
    g._update_longest_road()
    mid = chain_verts[3]
    adj = next(n for n in g.board.neighbors[mid] if n not in chain_verts)
    g.players[1].roads.add(tuple(sorted((mid, adj))))
    for r in RESOURCES:
        g.players[1].resources[r] = 3

    enc = TurnRootEncoder(g, 1)
    after = g.clone()
    after.apply(1, {'type': 'build_settlement', 'vertex': mid})
    assert after.road_lengths[0] == 3
    assert enc.encode_afterstate(after) == encode_world(after, 1)
    assert enc.encode_purchase_variants(after, CARDS) == encode_world_purchase_variants(after, 1, CARDS)

    # Settle AND immediately upgrade to city in the same turn (added_setts is empty!).
    after_city = after.clone()
    after_city.apply(1, {'type': 'build_city', 'vertex': mid})
    assert mid not in after_city.players[1].settlements
    assert mid in after_city.players[1].cities
    assert enc.encode_afterstate(after_city) == encode_world(after_city, 1)
    assert enc.encode_purchase_variants(after_city, CARDS) == encode_world_purchase_variants(after_city, 1, CARDS)

    # Crossing end_turn falls back cleanly without returning stale globals.
    after_end = after.clone()
    after_end.apply(1, {'type': 'end_turn'})
    assert enc.encode_afterstate(after_end) == encode_world(after_end, 1)


def test_buyfix_t9_pick_and_purchase_variants_match_encode_world_bitwise(monkeypatch):
    from catan_ai import tiles_value as tv
    from catan_ai.purchase_scoring import PVSearchTilesBuyFixPlanner, purchase_variants

    class _FakeNet:
        def __init__(self, *_args, **_kwargs):
            pass

        def logits(self, rows):
            return [sum(v * (i + 1) for i, v in enumerate(r[:32])) * 1e-3 for r in rows]

    monkeypatch.setattr(tv, 'TilesValueNet', _FakeNet)
    monkeypatch.setattr(tv, 'load_tiles_value_net', lambda *_a, **_k: _FakeNet())

    g = Game.new(['a', 'b', 'c', 'd'], 31)
    bots = [make_policy('planner_offer_accept', 200 + s) for s in range(4)]
    for _ in range(110):
        if g.winner is not None:
            break
        s = g.current
        g.apply(s, bots[s].choose(Observation.for_policy(g, s, bots[s]), s))
    while g.winner is None and g.phase != 'actions':
        s = g.current
        g.apply(s, bots[s].choose(Observation.for_policy(g, s, bots[s]), s))
    assert g.winner is None
    seat = g.current
    # Ensure seat can afford both a build and a development purchase.
    for r in RESOURCES:
        g.players[seat].resources[r] = max(g.players[seat].resources[r], 3)
    planner = PVSearchTilesBuyFixPlanner()
    view = Observation.for_policy(g, seat, planner)
    base_world = planner._world(view)
    root_enc = TurnRootEncoder(base_world, seat)

    # Compare purchase_variants directly with and without TurnRootEncoder.
    buy_world = base_world.clone()
    buy_world.players[seat].pay('development')
    ref_pv = purchase_variants(buy_world, seat, view)
    got_pv = purchase_variants(buy_world, seat, view, _root_encoder=root_enc)
    assert got_pv == ref_pv

    # Compare PVSearchTilesBuyFixPlanner._pick action and encoded rows against pure encode_world.
    captured_inc = []
    orig_logits = planner._logits

    def _rec_inc(rows):
        captured_inc.extend(rows)
        return orig_logits(rows)

    planner._logits = _rec_inc
    pick_inc = planner._pick(view, seat)
    assert pick_inc is not None

    # Recompute exact reference rows via encode_world directly.
    captured_ref = []
    monkeypatch.setattr(TurnRootEncoder, 'encode_afterstate', lambda self, w: encode_world(w, self.seat))
    monkeypatch.setattr(
        TurnRootEncoder,
        'encode_purchase_variants',
        lambda self, w, cards=CARDS: encode_world_purchase_variants(w, self.seat, cards),
    )

    def _rec_ref(rows):
        captured_ref.extend(rows)
        return orig_logits(rows)

    planner._logits = _rec_ref
    pick_ref = planner._pick(view, seat)
    assert pick_inc == pick_ref
    assert captured_inc == captured_ref


