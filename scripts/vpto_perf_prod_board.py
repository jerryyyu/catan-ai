"""Game-scoped public board reuse in the single-process local ladder diagnostic."""
from contextlib import contextmanager
from dataclasses import replace
import json
from threading import get_ident
from unittest.mock import patch

from catan_ai.engine import FrozenDict
from tools.openhex import board, state


class StaticBoard:
    """Cache one validated conversion. Never retain state, player data or a live board dict."""

    def __init__(self):
        self.owner = get_ident()
        self.key = self.entry = None
        self.hits = self.misses = 0

    def __call__(self, static, *, check_standard=True):
        if get_ident() != self.owner or check_standard is not True:
            return board.engine_board(static, check_standard=check_standard)
        # Only the two public inputs to engine_board. Build a fresh content
        # key even when a driver mutates and resubmits the original object.
        key = json.dumps([static.get('tiles'), static.get('ports', [])], allow_nan=False)
        if key != self.key:
            result, mapping = board.engine_board(static)
            # The planner and encoder cache geometry by board identity. Keep
            # the frozen Board, including read-only derived lookup tables.
            for name in ('_edge_index', '_port_masks'):
                object.__setattr__(result, name, FrozenDict(getattr(result, name)))
            self.entry = result, mapping
            self.key = key
            self.misses += 1
        else:
            self.hits += 1
        result, mapping = self.entry
        # Return fresh mappings so callers cannot mutate the cached transform.
        return result, replace(mapping, hex_to_tile=mapping.hex_to_tile.copy(),
                               vertex_to_engine=mapping.vertex_to_engine.copy(),
                               edge_to_engine=mapping.edge_to_engine.copy())


@contextmanager
def local_board():
    """Only for a serial benchmark subprocess. No service uses this patch."""
    if state.engine_board is not board.engine_board:
        raise RuntimeError('unexpected or nested board converter')
    cache = StaticBoard()
    with patch.object(state, 'engine_board', cache):
        yield cache
