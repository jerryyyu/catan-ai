"""Coast cache in ``tools/openhex/board.check_base_board``: same results and exceptions as the uncached
derivation, with terrain, number and port validation still run on every call.

The board tests run from ``tests/fixtures/openhex/standard_board.json``. The seat-view parity test folds the
fixture archive through the pinned reference engine and skips when ``runs/external/openhex`` is absent
(``scripts/openhex_build.py``).
"""
import copy
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts'):
    sys.path.insert(0, str(p))

import tools.openhex.board as ob  # noqa: E402
from catan_ai.engine import DESERT, Resource  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
FIXTURE = json.loads((ROOT / 'tests' / 'fixtures' / 'openhex' / 'standard_board.json').read_text())['board']
ARCHIVE = ROOT / 'tests' / 'fixtures' / 'openhex' / 'archive'


def uncached_check_base_board(board) -> None:
    """``check_base_board`` before the cache (main at 03d33bb), verbatim."""
    terrain = {}
    for t in board.tiles:
        terrain[t.resource] = terrain.get(t.resource, 0) + 1
    if terrain != ob.STANDARD_TERRAIN:
        raise ob.BoardMappingError(f'non-standard terrain mix {terrain}')
    numbers = sorted(t.number for t in board.tiles if t.number is not None)
    if numbers != ob.STANDARD_NUMBERS:
        raise ob.BoardMappingError(f'non-standard number tokens {numbers}')
    ports = {}
    for _, kind in board.ports:
        ports[kind] = ports.get(kind, 0) + 1
    if ports != ob.STANDARD_PORTS:
        raise ob.BoardMappingError(f'non-standard ports {ports}')
    coast = {e for e in board.edges if sum(set(e) <= set(t.vertices) for t in board.tiles) == 1}
    if any(edge not in coast for edge, _ in board.ports):
        raise ob.BoardMappingError('port off the coast')


def outcome(fn, board):
    try:
        return ('ok', fn(board))
    except Exception as exc:  # noqa: BLE001 - the exception type and message are the result
        return (type(exc).__name__, str(exc))


def base():
    return ob.engine_board(FIXTURE, check_standard=False)[0]


def corrupted_boards():
    b = base()
    tiles, ports = list(b.tiles), list(b.ports)
    land = next(i for i, t in enumerate(tiles) if t.resource != DESERT)
    other = next(r for r in Resource if r != tiles[land].resource)
    yield 'terrain', replace(b, tiles=tuple(replace(t, resource=other) if i == land else t for i, t in enumerate(tiles)))
    yield 'number', replace(b, tiles=tuple(replace(t, number=7) if i == land else t for i, t in enumerate(tiles)))
    yield 'port kind', replace(b, ports=((ports[0][0], Resource.ORE if ports[0][1] is None else None),) + tuple(ports[1:]))
    yield 'port dropped', replace(b, ports=tuple(ports[1:]))
    coast = {e for e in b.edges if sum(set(e) <= set(t.vertices) for t in b.tiles) == 1}
    inland = next(e for e in b.edges if e not in coast)
    yield 'port inland', replace(b, ports=((inland, ports[0][1]),) + tuple(ports[1:]))


def test_valid_board_matches_uncached_and_repeats():
    b = base()
    ob.coast_edges.cache_clear()
    for _ in range(3):
        assert outcome(ob.check_base_board, b) == outcome(uncached_check_base_board, b) == ('ok', None)
    assert ob.coast_edges.cache_info().hits >= 2


@pytest.mark.parametrize('name,board', list(corrupted_boards()), ids=lambda x: x if isinstance(x, str) else '')
def test_corrupted_board_raises_like_uncached(name, board):
    ob.check_base_board(base())          # warm the cache on the valid geometry first
    expected = outcome(uncached_check_base_board, board)
    assert expected[0] == 'BoardMappingError', name
    assert outcome(ob.check_base_board, board) == expected


def test_corrupted_openhex_boards_still_raise_after_warm_cache():
    ob.engine_board(FIXTURE)
    bad_port = copy.deepcopy(FIXTURE)
    generic = next(p for p in bad_port['ports'] if p.get('resource') is None)
    generic.update(rate=2, resource='ore')
    bad_terrain = copy.deepcopy(FIXTURE)
    land = next(t for t in bad_terrain['tiles'] if t['terrain'] == 'forest')
    land['terrain'] = 'hills'
    for board in (bad_port, bad_terrain):
        with pytest.raises(ob.BoardMappingError):
            ob.engine_board(board)


def test_coast_edges_equals_uncached_derivation_on_every_symmetry():
    b = base()
    want = {e for e in b.edges if sum(set(e) <= set(t.vertices) for t in b.tiles) == 1}
    got = ob.coast_edges(tuple(b.edges), tuple(tuple(t.vertices) for t in b.tiles))
    assert got == want and isinstance(got, frozenset) and len(got) == 30


@pytest.mark.skipif(not HAVE_REFERENCE, reason='runs/external/openhex absent (scripts/openhex_build.py)')
def test_reconstruct_seat_views_identical_with_and_without_cache(monkeypatch):
    import openhex_replay_rows as ohr
    from tools.openhex.state import reconstruct

    def views(gid):
        rep = json.loads((ARCHIVE / 'replays' / f'{gid}.json').read_text())
        snapshots, _ = ohr.fold(rep)
        board = ohr.static_board(rep)
        out = []
        for turn, state_json, colors in snapshots:
            for color in colors:
                game, obs, ctx = reconstruct(ohr.seat_view(state_json, color), color, board, decision='actions')
                out.append((turn, color, ctx['seat'], repr(obs), repr(game.board)))
        return out

    ids = sorted(p.stem for p in (ARCHIVE / 'replays').glob('*.json'))
    ob.coast_edges.cache_clear()
    cached = [views(g) for g in ids]
    monkeypatch.setattr(ob, 'check_base_board', uncached_check_base_board)
    uncached = [views(g) for g in ids]
    assert cached == uncached and sum(map(len, cached)) > 0
