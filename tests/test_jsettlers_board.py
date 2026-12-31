"""JSettlers classic board <-> engine board mapping round trip on JSettlers-generated boards."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from jsbridge.board import BoardMappingError, engine_board

BOARDS = json.loads((ROOT / 'tools' / 'jsettlers' / 'fixtures' / 'boards.json').read_text())


def test_fixture_has_enough_generated_boards():
    assert len(BOARDS) >= 50
    # Different boards, not one board repeated.
    assert len({json.dumps(b['hexes'], sort_keys=True) for b in BOARDS}) == len(BOARDS)


def test_rejects_non_standard_board():
    js = json.loads(json.dumps(BOARDS[0]))
    js['hexes'][0]['type'] = 1 if js['hexes'][0]['type'] != 1 else 2
    with pytest.raises(BoardMappingError):
        engine_board(js)
