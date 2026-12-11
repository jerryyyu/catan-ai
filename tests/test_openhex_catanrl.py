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


def test_v2_overlay_checks_package_inventory_and_unmodified_modules(tmp_path, monkeypatch):
    from hashlib import sha256

    from tools.openhex import catanrl

    release = tmp_path / 'release'
    stock = release / 'src/catanrl'
    target = tmp_path / 'v2'
    overlay = target / 'upstream/catanrl'
    for package in (stock, overlay):
        (package / 'bridge').mkdir(parents=True)
        (package / '__init__.py').write_text('')
        (package / 'bridge/openhex.py').write_text('# pinned\n')
    (overlay / 'bridge/openhex.py').write_text('# compatible\n')
    bridge_sha = sha256(b'# compatible\n').hexdigest()
    monkeypatch.setattr(catanrl, 'V2_ROOT', target)

    assert len(catanrl.verify_v2_overlay(release, bridge_sha)) == 64

    (overlay / '__init__.py').write_text('# edited\n')
    with pytest.raises(ValueError, match='package source: __init__'):
        catanrl.verify_v2_overlay(release, bridge_sha)

    (overlay / 'unexpected.py').touch()
    with pytest.raises(ValueError, match='package file inventory'):
        catanrl.verify_v2_overlay(release, bridge_sha)


def test_rule_rewriter_rejects_source_outside_the_declared_release():
    from tools.openhex.catanrl_rules import corrected_source

    with pytest.raises(ValueError, match='unexpected upstream source'):
        corrected_source('cppanatron/src/board.cpp', b'other release', {})



def test_rule_rewriter_refuses_unpinned_local_edits(tmp_path):
    from tools.openhex.catanrl_rules import load_edits

    path = tmp_path / 'local-edits.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='differs from the pinned diagnostic'):
        load_edits(path)


@pytest.mark.skipif(not REFERENCE.exists(), reason='requires the pinned OpenHex engine')
@pytest.mark.parametrize('setup', [True, False])
def test_stripping_static_geometry_before_privacy_filter_matches_reference_view(setup):
    from tools.openhex.client import hidden_info

    table = LocalTable(901)
    table.state.is_setup_phase = setup
    owner = table.state.turn_order[0]
    other = table.state.turn_order[1]
    table.state.get_player(owner).hand[table.oh.Resource.ORE] = 2
    table.state.get_player(other).hand[table.oh.Resource.WHEAT] = 3

    for color in table.colors:
        expected = hidden_info().filter_state_for_player(table._to_json(table.state), color)
        table._strip(expected)
        table._rename(expected)
        assert table.view(color)['state'] == expected

    public = table.view(owner.value)['state']
    visible_other = next(player for player in public['players'] if player['color'] == other.value)
    assert visible_other['hand'] == {}
    assert visible_other['handSize'] == 3
    assert ('tiles' in public['board']) == setup
    assert ('ports' in public['board']) == setup
