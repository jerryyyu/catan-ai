from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts.vpto_perf_prod_board import local_board
from tools.openhex import board, state


def test_board_cache_revalidates_and_isolates():
    static = json.loads((Path(__file__).parent / 'fixtures/openhex/standard_board.json').read_text())['board']
    original = board.engine_board(static)
    with local_board() as cache:
        first, mapping = state.engine_board(static)
        assert (first, mapping) == original
        with pytest.raises(TypeError):
            first._edge_index.clear()
        with pytest.raises(TypeError):
            first._port_masks.clear()
        mapping.hex_to_tile.clear()
        second, mapping = state.engine_board(deepcopy(static))
        assert second is first
        assert (second, mapping) == original
        assert second._edge_index and second._port_masks
        assert cache.misses == cache.hits == 1
        static['tiles'][0]['terrain'] = 'invalid'
        with pytest.raises(board.BoardMappingError):
            state.engine_board(static)
        with pytest.raises(RuntimeError, match='nested'):
            with local_board():
                pass
    assert state.engine_board is board.engine_board


def test_board_cache_does_not_skip_privacy_or_retain_pieces():
    from tools.openhex.client import LocalTable, REFERENCE
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('requires pinned OpenHex checkout')
    table = LocalTable(7)
    from openhex.json_codec import convert_state_field_names, to_json
    me = table.colors[0]
    static = table.static_board()['board']
    view = table.view(me)['state']
    _, expected, _ = state.reconstruct(view, me, static)
    raw = convert_state_field_names(to_json(table.state))
    with local_board() as cache:
        _, first, _ = state.reconstruct(view, me, static)
        assert first == expected
        with pytest.raises(state.SnapshotError, match='not a filtered player view'):
            state.reconstruct(raw, me, static)
        moved = deepcopy(view)
        moved['board'].setdefault('settlements', []).append(dict(player=me, vertex=static['ports'][0]['edge'][0]))
        _, after, _ = state.reconstruct(moved, me, static)
        assert cache.misses == cache.hits == 1
    assert after == state.reconstruct(moved, me, static)[1]
    assert after.players != first.players and after.actions != first.actions


def test_counted_setup_roundtrip():
    from tools.openhex.client import LocalTable, REFERENCE, SeatDriver
    from tools.openhex.decide_counted import CountedBridge, local_events
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('requires pinned OpenHex checkout')

    def trace():
        table = LocalTable(7)
        observed = []

        class FirstLegal:
            def choose(self, view, seat):
                observed.append((seat, view))
                return view.actions[0]

        for color in table.colors:
            client = table.client(color)
            bridge = CountedBridge(factory=lambda seed: FirstLegal(), events_for=local_events(client))
            table.seats[color] = SeatDriver(client, bridge, 'setup')
        for _ in range(16):
            assert table.seats[table.actors()[0]].step() == 'acted'
        assert table.actions == len(observed) == 16
        for driver in table.seats.values():
            assert not driver.bridge.counting_fallbacks and not driver.bridge.reply_fallbacks
            assert not any(driver.stats.get(k) for k in ('errors', 'rejected', 'defaults'))
        return table.log, observed, [driver.bridge.diagnostics for driver in table.seats.values()]

    expected = trace()
    with local_board() as cache:
        assert trace() == expected
        assert (cache.misses, cache.hits) == (1, 15)
