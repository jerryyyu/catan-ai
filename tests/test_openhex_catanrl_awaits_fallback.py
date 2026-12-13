"""A CatanRL seat that OpenHex awaits while its upstream replay is over on a placeholder win.

devcard-d12-dev-v2 crl-arm, seed 16132614, rotation 1: orange holds ten points with a hidden
victory point card, and OpenHex plays on until orange's turn. White's upstream replay re-deals
the unseen development cards and red's next card makes red win the replay, so white's seat
stands aside (#410). Then it is white's turn: OpenHex waits on white's roll, which the stood-aside
seat refused to make (the crash). The released hosted daemon's planning-failure fallback rolls.
The fixture is white's worker polls that carry events or sent actions, and the last one.
"""

import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex import catanrl  # noqa: E402

FIXTURE = ROOT / 'tests/fixtures/openhex/catanrl_awaits_roll_16132614.json.gz'


def test_fixture_is_openhex_polls_only():
    fixture = json.loads(gzip.decompress(FIXTURE.read_bytes()))
    assert (fixture['seed'], fixture['rotation']) == (16132614, 1)
    polls = fixture['polls']
    assert {key for poll in polls for key in poll} == {'op', 'id', 'color', 'state', 'events', 'sent'}
    assert {poll['color'] for poll in polls} == {'white'}
    last = polls[-1]['state']
    assert (last['currentPlayer'], last['pendingAction'], last['winner']) == ('white', {'type': 'rollDice'}, None)


@pytest.mark.skipif(not (catanrl.V2_ROOT.exists() and catanrl.LOCAL_CRITIC.is_file()),
                    reason='requires the hash-pinned CatanRL OpenHex v2 artifacts')
def test_awaited_seat_plays_the_fallback_after_a_placeholder_win():
    polls = json.loads(gzip.decompress(FIXTURE.read_bytes()))['polls']
    worker = catanrl.Runtime(catanrl.ROOT / 'runs/external/catanrl', 'openhex-v2-tight-batch')
    try:
        for poll in polls[:-1]:
            result = worker.call(poll)
        assert result['actions'] == [] and result['placeholder_winner'] == 'RED'
        assert result.get('placeholder_fallbacks', 0) == 0
        last = polls[-1]
        idle = {**last, 'events': [], 'sent': [], 'state': {**last['state'], 'currentPlayer': 'blue'}}
        assert worker.call(idle)['actions'] == []                # not awaited: still stands aside
        result = worker.call(last)                              # awaited: before the fix, a RuntimeError
        assert result['actions'] == [{'type': 'rollDice'}]
        assert result['placeholder_winner'] == 'RED' and result['placeholder_fallbacks'] == 1
        assert result['native_fallbacks'] == 1 and result['replay_mismatches'] == 0
    finally:
        worker.close()
