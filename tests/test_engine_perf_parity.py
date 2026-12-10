"""Parity and adversarial validation regressions for bitmask/incremental engine optimizations."""
from copy import deepcopy
from dataclasses import asdict, replace
import pickle
import random

import pytest

from catan_ai.engine import Board, Game, IllegalAction, Resource, RESOURCES
from catan_ai.scoring import longest_road


def _ref_legal_settlements(game: Game, seat: int, setup: bool = False) -> list[int]:
    if len(game.players[seat].settlements) >= 5:
        return []
    occupied = game.occupied()
    available = [
        v for v in range(len(game.board.vertices))
        if v not in occupied and not any(n in occupied for n in game.board.neighbors[v])
    ]
    if setup:
        return available
    connected = {v for edge in game.players[seat].roads for v in edge}
    return [v for v in available if v in connected]


def _ref_legal_roads(game: Game, seat: int) -> list[tuple[int, int]]:
    if len(game.players[seat].roads) >= 15:
        return []
    owned = game.road_owner()
    connected = set(game.players[seat].settlements) | set(game.players[seat].cities)
    connected |= {v for edge in game.players[seat].roads for v in edge}
    occupied = game.occupied()
    return [
        edge for edge in game.board.edges
        if edge not in owned and any(v in connected and occupied.get(v, seat) == seat for v in edge)
    ]


def _ref_trade_rates(game: Game, seat: int) -> dict[Resource, int]:
    buildings = game.players[seat].settlements | game.players[seat].cities
    generic = 4
    specific = set()
    for vertices, kind in game.board.ports:
        if buildings.intersection(vertices):
            if kind is None:
                generic = 3
            else:
                specific.add(kind)
    return {r: 2 if r in specific else generic for r in RESOURCES}


def test_board_derived_tables_preserve_dataclass_equality_pickle_and_asdict():
    b1 = Board.random(random.Random(123))
    b2 = Board(b1.tiles, b1.vertices, b1.edges, b1.neighbors, b1.ports)
    assert b1 == b2
    assert hash(b1) == hash(b2)
    assert set(asdict(b1)) == {'tiles', 'vertices', 'edges', 'neighbors', 'ports'}
    b3 = replace(b1, ports=b1.ports)
    assert b3 == b1
    assert pickle.loads(pickle.dumps(b1)) == b1
    assert deepcopy(b1) == b1


def test_exact_action_validation_rejects_bool_float_nan_and_extra_keys():
    g = Game.new(['a', 'b', 'c', 'd'], 7)
    legal = g.legal_actions(0)
    v = legal[0]['vertex']
    # Reject bool for int (True == 1, False == 0 in Python), float for int, NaN/Inf, extra keys.
    for bad in (
        {'type': 'build_settlement', 'vertex': True if v == 1 else False},
        {'type': 'build_settlement', 'vertex': float(v)},
        {'type': 'build_settlement', 'vertex': float('nan')},
        {'type': 'build_settlement', 'vertex': float('inf')},
        {'type': 'build_settlement', 'vertex': v, 'extra': 1},
        {'type': 'build_settlement', 'vertex': v, 1: 'non_str_key'},
    ):
        with pytest.raises(IllegalAction):
            g.apply(0, bad)
    # Valid action still applies cleanly.
    g.apply(0, {'type': 'build_settlement', 'vertex': v})
    assert g.phase == 'setup_road'


def test_bitmask_legality_trade_rates_and_incremental_longest_road_match_reference():
    rng = random.Random(2026)
    for seed in range(50, 90):
        g = Game.new(['a', 'b', 'c', 'd'], seed)
        step = 0
        while g.winner is None and g.turn < 120:
            s = g.current
            assert g._legal_settlements(s, setup=g.phase == 'setup_settlement') == _ref_legal_settlements(
                g, s, setup=g.phase == 'setup_settlement'
            )
            assert g._legal_roads(s) == _ref_legal_roads(g, s)
            ref_rates = _ref_trade_rates(g, s)
            assert g.trade_rates(s) == ref_rates
            for r in RESOURCES:
                assert g.trade_rate(s, r) == ref_rates[r]
            legal = g.legal_actions(s)
            action = legal[rng.randrange(len(legal))]
            g.apply(s, action)
            # Every road/settlement step must match full 4-seat longest_road recomputation.
            if action['type'] in ('build_road', 'build_settlement'):
                occupied = g.occupied()
                expected = [
                    longest_road(p.roads, {v for v, o in occupied.items() if o != seat})
                    for seat, p in enumerate(g.players)
                ]
                assert g.road_lengths == expected
            step += 1


def test_incremental_longest_road_handles_opponent_settlement_split():
    g = Game.new(['a', 'b', 'c', 'd'], 99)
    # Find a 6-edge simple chain whose midpoint has a 3rd neighbor not in the chain.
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
    chain_edges = [tuple(sorted((chain_verts[i], chain_verts[i + 1]))) for i in range(6)]
    g.phase = 'actions'
    g.current = 1
    g.players[0].roads = set(chain_edges)
    g._update_longest_road()
    assert g.road_lengths[0] == 6
    assert g.longest_road_holder == 0

    # Seat 1 builds a settlement on the middle vertex chain_verts[3] (degree 2 in seat 0's road).
    mid = chain_verts[3]
    adj = next(n for n in g.board.neighbors[mid] if n not in chain_verts)
    g.players[1].roads.add(tuple(sorted((mid, adj))))
    for r in (Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN):
        g.players[1].resources[r] = 2
    g.apply(1, {'type': 'build_settlement', 'vertex': mid})
    assert g.road_lengths[0] == 3
    assert g.longest_road_holder is None


def test_legacy_board_pickle_without_derived_tables_restores_cleanly():
    g = Game.new(['a', 'b', 'c', 'd'], 17)
    # Simulate a legacy pickle produced on main (only dataclass fields, no derived _* tables).
    legacy_board = Board.__new__(Board)
    legacy_board.__dict__.update({
        'tiles': g.board.tiles,
        'vertices': g.board.vertices,
        'edges': g.board.edges,
        'neighbors': g.board.neighbors,
        'ports': g.board.ports,
    })
    g.board = legacy_board
    restored = pickle.loads(pickle.dumps(g))
    assert restored.legal_actions(0) == Game.new(['a', 'b', 'c', 'd'], 17).legal_actions(0)
    assert restored.trade_rates(0) == {r: 4 for r in RESOURCES}


def test_enum_backed_resource_actions_are_accepted():
    g = Game.new(['a', 'b', 'c', 'd'], 23)
    g.phase = 'discard'
    g.current = 0
    g.robber_actor = 0
    g.return_phase = 'actions'
    g.discard_remaining = {0: 1}
    g.players[0].resources[Resource.WOOL] = 8
    g.apply(0, {'type': 'discard', 'resource': Resource.WOOL})
    assert g.phase == 'robber'
    assert g.players[0].resources[Resource.WOOL] == 7

    # Also test bank_trade and year_of_plenty with Resource enum values.
    g.phase = 'actions'
    g.players[0].resources[Resource.WOOL] = 4
    g.apply(0, {'type': 'bank_trade', 'give': Resource.WOOL, 'receive': Resource.ORE})
    assert g.players[0].resources[Resource.ORE] == 1

    g.players[0].development.append(('year_of_plenty', -1))
    g.apply(0, {'type': 'play_development', 'card': 'year_of_plenty',
                'resources': [Resource.BRICK, Resource.LUMBER]})
    assert g.players[0].resources[Resource.BRICK] == 1
    assert g.players[0].resources[Resource.LUMBER] == 1
