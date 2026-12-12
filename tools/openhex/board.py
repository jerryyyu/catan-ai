"""Geometric mapping between an OpenHex board (cube coordinates) and the engine board.

OpenHex hexes are cube coordinates ``(x, y, z)`` with ``x + y + z = 0``; the east neighbour is
``(+1, 0, -1)``. A hex centre is placed at axial ``q = x, r = y`` with the engine's pointy-top
scaling ``(sqrt(3) * (q + r / 2), 1.5 * r)``, so neighbours are ``sqrt(3)`` apart exactly as the
engine template's tiles. Vertices are cube points with sum 1 (type A) or 2 (type B); a vertex's
position is the centroid of its three hexes, computed from the spec's cube formulas (a coastal
vertex's off-board water hexes included). Edges are ``(type A, type B)`` vertex pairs.

The engine board (``Board.random``) is a pointy-top 19-hex layout. The mapping is the one of the
twelve lattice symmetries (six rotations, optionally reflected) that sends every OpenHex land hex
onto an engine tile; vertices and edges follow by position. Every element must map 1:1 or
``BoardMappingError`` is raised. Nothing here imports the OpenHex reference engine.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from functools import lru_cache

from catan_ai.engine import DESERT, Board, Resource

SQRT3 = math.sqrt(3)

TERRAIN = {'forest': Resource.LUMBER, 'hills': Resource.BRICK, 'pasture': Resource.WOOL,
           'fields': Resource.GRAIN, 'mountains': Resource.ORE, 'desert': DESERT}
TERRAIN_NAME = {v: k for k, v in TERRAIN.items()}
RESOURCE = {'wood': Resource.LUMBER, 'brick': Resource.BRICK, 'sheep': Resource.WOOL,
            'wheat': Resource.GRAIN, 'ore': Resource.ORE}
RESOURCE_NAME = {v: k for k, v in RESOURCE.items()}

STANDARD_TERRAIN = {Resource.BRICK: 3, Resource.LUMBER: 4, Resource.WOOL: 4, Resource.GRAIN: 4,
                    Resource.ORE: 3, DESERT: 1}
STANDARD_NUMBERS = sorted([2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12])
STANDARD_PORTS = {None: 4, **{r: 1 for r in Resource}}

Cube = tuple[int, int, int]


class BoardMappingError(ValueError):
    pass


def cube(point: dict) -> Cube:
    return int(point['x']), int(point['y']), int(point['z'])


def point(c: Cube) -> dict:
    return {'x': c[0], 'y': c[1], 'z': c[2]}


def hex_xy(h: Cube) -> tuple[float, float]:
    x, y, _ = h
    return SQRT3 * (x + y / 2), 1.5 * y


def hex_vertices(h: Cube) -> list[Cube]:
    """The six vertices of a hex (spec section 3: N, NE, SE, S, SW, NW)."""
    x, y, z = h
    return [(x + 1, y, z + 1), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)]


def vertex_hexes(v: Cube) -> list[Cube]:
    x, y, z = v
    if x + y + z == 1:
        return [(x - 1, y, z), (x, y - 1, z), (x, y, z - 1)]
    if x + y + z == 2:
        return [(x - 1, y, z - 1), (x - 1, y - 1, z), (x, y - 1, z - 1)]
    raise BoardMappingError(f'not a vertex: {v}')


def edge_key(a: Cube, b: Cube) -> tuple[Cube, Cube]:
    """Canonical edge: type A (sum 1) first."""
    if sum(a) == 1 and sum(b) == 2:
        return a, b
    if sum(a) == 2 and sum(b) == 1:
        return b, a
    raise BoardMappingError(f'not an edge: {a} {b}')


def vertex_xy(v: Cube) -> tuple[float, float]:
    pts = [hex_xy(h) for h in vertex_hexes(v)]
    return sum(p[0] for p in pts) / 3, sum(p[1] for p in pts) / 3


def _transforms():
    for reflect in (False, True):
        for k in range(6):
            c, s = math.cos(math.radians(60 * k)), math.sin(math.radians(60 * k))

            def t(p, c=c, s=s, reflect=reflect):
                x, y = p
                if reflect:
                    y = -y
                return (c * x - s * y, s * x + c * y)
            yield (reflect, k), t


def _key(p, digits=3):
    return (round(p[0], digits) + 0.0, round(p[1], digits) + 0.0)


@lru_cache(maxsize=1)
def template() -> Board:
    """Engine board geometry (tile coordinates, vertex and edge indices)."""
    return Board.random(random.Random(0))


@dataclass(frozen=True)
class BoardMap:
    transform: tuple[bool, int]
    hex_to_tile: dict[Cube, int]
    vertex_to_engine: dict[Cube, int]
    edge_to_engine: dict[tuple[Cube, Cube], tuple[int, int]]

    @property
    def tile_to_hex(self):
        return {v: k for k, v in self.hex_to_tile.items()}

    @property
    def engine_to_vertex(self):
        return {v: k for k, v in self.vertex_to_engine.items()}

    @property
    def engine_to_edge(self):
        return {v: k for k, v in self.edge_to_engine.items()}

    def edge(self, pair) -> tuple[int, int]:
        """Engine edge of an OpenHex ``[vertex, vertex]`` pair (either order)."""
        return self.edge_to_engine[edge_key(cube(pair[0]), cube(pair[1]))]


def tiles_of(board: dict) -> list[dict]:
    tiles = board.get('tiles')
    if not tiles:
        raise BoardMappingError('board has no tiles (the static board must be restored after setup)')
    return tiles


def tile_hex(tile: dict) -> Cube:
    return cube(tile['hex'] if 'hex' in tile else tile['location'])


def pair_of(item: dict) -> list[dict]:
    """The vertex pair of a port or road under API (``edge``) or internal (``vertices``) names."""
    return item['edge'] if 'edge' in item else item['vertices']


def board_map(board: dict) -> BoardMap:
    return _board_map(tuple(sorted(tile_hex(t) for t in tiles_of(board))))


@lru_cache(maxsize=8)
def _board_map(hexes: tuple[Cube, ...]) -> BoardMap:
    engine = template()
    if len(hexes) != len(engine.tiles) or len(set(hexes)) != len(hexes):
        raise BoardMappingError(f'expected {len(engine.tiles)} distinct land hexes, got {len(hexes)}')
    if any(sum(h) != 0 for h in hexes):
        raise BoardMappingError('hex coordinates must sum to 0')
    tile_index = {_key((SQRT3 * (t.q + t.r / 2), 1.5 * t.r)): i for i, t in enumerate(engine.tiles)}
    vertex_index = {_key(p): i for i, p in enumerate(engine.vertices)}
    vertices = sorted({v for h in hexes for v in hex_vertices(h)})
    edges = sorted({edge_key(vs[i], vs[(i + 1) % 6]) for h in hexes for vs in [hex_vertices(h)] for i in range(6)})
    for name, t in _transforms():
        hex_to_tile = {}
        for h in hexes:
            tile = tile_index.get(_key(t(hex_xy(h))))
            if tile is None:
                break
            hex_to_tile[h] = tile
        if len(hex_to_tile) != len(hexes) or len(set(hex_to_tile.values())) != len(hexes):
            continue
        vertex_to_engine = {}
        for v in vertices:
            index = vertex_index.get(_key(t(vertex_xy(v))))
            if index is None:
                raise BoardMappingError(f'vertex {v} has no engine vertex')
            vertex_to_engine[v] = index
        if len(vertices) != len(engine.vertices) or len(set(vertex_to_engine.values())) != len(engine.vertices):
            raise BoardMappingError('vertices do not map 1:1 onto engine vertices')
        for h, tile in hex_to_tile.items():
            if {vertex_to_engine[v] for v in hex_vertices(h)} != set(engine.tiles[tile].vertices):
                raise BoardMappingError(f'hex {h} corners differ from engine tile {tile}')
        engine_edges = set(engine.edges)
        edge_to_engine = {}
        for a, b in edges:
            pair = tuple(sorted((vertex_to_engine[a], vertex_to_engine[b])))
            if pair not in engine_edges:
                raise BoardMappingError(f'edge {a}-{b} is not an engine edge')
            edge_to_engine[(a, b)] = pair
        if len(edges) != len(engine_edges) or len(set(edge_to_engine.values())) != len(engine_edges):
            raise BoardMappingError('edges do not map 1:1 onto engine edges')
        return BoardMap(name, hex_to_tile, vertex_to_engine, edge_to_engine)
    raise BoardMappingError('no lattice symmetry maps OpenHex land hexes onto engine tiles')


def port_kind(port: dict):
    resource = port.get('resource')
    rate = int(port['rate'])
    if resource is None:
        if rate != 3:
            raise BoardMappingError(f'generic port with rate {rate}')
        return None
    if rate != 2 or resource not in RESOURCE:
        raise BoardMappingError(f'unsupported port {port}')
    return RESOURCE[resource]


def engine_board(board: dict, *, check_standard: bool = True) -> tuple[Board, BoardMap]:
    """Engine Board with OpenHex's terrain, numbers and ports, plus the coordinate map."""
    m = board_map(board)
    base = template()
    by_tile = {}
    for t in tiles_of(board):
        terrain = TERRAIN.get(t['terrain'])
        if terrain is None:
            raise BoardMappingError(f'unsupported terrain {t["terrain"]}')
        number = None if terrain == DESERT else t.get('number')
        if terrain != DESERT and number not in range(2, 13):
            raise BoardMappingError(f'bad number {number} at {tile_hex(t)}')
        by_tile[m.hex_to_tile[tile_hex(t)]] = (terrain, number)
    tiles = tuple(replace(t, resource=by_tile[i][0], number=by_tile[i][1]) for i, t in enumerate(base.tiles))
    ports = []
    for p in board.get('ports', []):
        try:
            edge = m.edge(pair_of(p))
        except KeyError as exc:
            raise BoardMappingError(f'port {pair_of(p)} is not a board edge') from exc
        ports.append((edge, port_kind(p)))
    out = replace(base, tiles=tiles, ports=tuple(ports))
    if check_standard:
        check_base_board(out)
    return out, m


def check_base_board(board: Board) -> None:
    terrain = {}
    for t in board.tiles:
        terrain[t.resource] = terrain.get(t.resource, 0) + 1
    if terrain != STANDARD_TERRAIN:
        raise BoardMappingError(f'non-standard terrain mix {terrain}')
    numbers = sorted(t.number for t in board.tiles if t.number is not None)
    if numbers != STANDARD_NUMBERS:
        raise BoardMappingError(f'non-standard number tokens {numbers}')
    ports = {}
    for _, kind in board.ports:
        ports[kind] = ports.get(kind, 0) + 1
    if ports != STANDARD_PORTS:
        raise BoardMappingError(f'non-standard ports {ports}')
    coast = coast_edges(tuple(board.edges), tuple(tuple(t.vertices) for t in board.tiles))
    if any(edge not in coast for edge, _ in board.ports):
        raise BoardMappingError('port off the coast')


@lru_cache(maxsize=8)
def coast_edges(edges: tuple[tuple[int, int], ...], tile_vertices: tuple[tuple[int, ...], ...]) -> frozenset:
    """Edges on exactly one land tile. Pure in its hashable geometry, so cached across reconstructs."""
    return frozenset(e for e in edges if sum(set(e) <= set(vs) for vs in tile_vertices) == 1)


def openhex_board_from_engine(board: Board, m: BoardMap) -> dict:
    """Inverse direction (round-trip test): OpenHex tiles and ports from an engine board."""
    tile_to_hex, e2e = m.tile_to_hex, m.engine_to_edge
    tiles = []
    for i, t in enumerate(board.tiles):
        tile = {'hex': point(tile_to_hex[i]), 'terrain': TERRAIN_NAME[t.resource]}
        if t.number is not None:
            tile['number'] = t.number
        tiles.append(tile)
    ports = []
    for edge, kind in board.ports:
        a, b = e2e[tuple(edge)]
        port = {'edge': [point(a), point(b)], 'rate': 3 if kind is None else 2}
        if kind is not None:
            port['resource'] = RESOURCE_NAME[kind]
        ports.append(port)
    return {'tiles': tiles, 'ports': ports}
