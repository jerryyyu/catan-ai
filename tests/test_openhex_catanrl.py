"""Contracts for the external arena seat and its OpenHex event view."""

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex.catanrl import CatanRLSeat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402


@pytest.mark.skipif(not REFERENCE.exists(), reason='requires the pinned OpenHex engine')
def test_local_events_follow_the_reference_privacy_filter():
    table = LocalTable(901)
    red, blue, other, _ = table.colors
    clients = {color: table.client(color) for color in table.colors}
    clients[red].enable_events()
    table._events.extend([
        {'type': 'devCardBought', 'player': red, 'card': 'knight'},
        {'type': 'resourceStolen', 'player': red, 'target': blue, 'resource': 'ore'},
    ])

    assert clients[red].get_events(-1)[0]['event']['card'] == 'knight'
    assert clients[blue].get_events(0)[0]['event']['resource'] == 'ore'
    assert clients[other].get_events(-1) == [
        {'seq': 0, 'event': {'type': 'devCardBought', 'player': red}},
        {'seq': 1, 'event': {'type': 'resourceStolen', 'player': red, 'target': blue}},
    ]
    assert clients[other].get_events(1) == []
    assert table._events[0]['card'] == 'knight'


@pytest.mark.skipif(not REFERENCE.exists(), reason='requires the pinned OpenHex engine')
def test_catanrl_seat_submits_only_the_workers_actions_and_refuses_rejection():
    table = LocalTable(900)
    color = table.colors[0]

    class Worker:
        def call(self, message):
            assert message['color'] == color
            assert len(message['state']['board']['tiles']) == 19
            return {'actions': [{'type': 'endTurn'}], 'upstream_ms': 0.1,
                    'native_fallbacks': 0, 'replay_mismatches': 0}

    seat = CatanRLSeat(table.client(color), color, 3, Worker())
    with pytest.raises(RuntimeError, match='catanrl action rejected'):
        seat.step()
    assert seat.stats['errors'] == 1
    assert table.actions == 0
