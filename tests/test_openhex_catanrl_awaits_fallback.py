"""A CatanRL seat that OpenHex awaits while its upstream replay is over on a placeholder win.

devcard-d12-dev-v2 crl-arm, seed 16132614, rotation 1: orange holds ten points with a hidden
victory point card, and OpenHex plays on until orange's turn. White's upstream replay re-deals
the unseen development cards and red's next card makes red win the replay, so white's seat
stands aside (#410). Then it is white's turn: OpenHex waits on white's roll, which the stood-aside
seat refused to make (the crash). The seat now plays mandatory_move from its seat-visible state
(the frozen replay would discard nothing and end the turn at a robber move: Codex HOLD on #440).
The fixture is white's worker polls that carry events or sent actions, and the last one.
"""

import gzip
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex import catanrl, client  # noqa: E402
from tools.openhex.catanrl_worker import hex_vertices, mandatory_move  # noqa: E402

FIXTURE = ROOT / 'tests/fixtures/openhex/catanrl_awaits_roll_16132614.json.gz'
ROBBER, STEAL, DISCARD = 10, 11, 50  # fixture polls: white's moveRobber, its steal, its discard of four


def polls():
    return json.loads(gzip.decompress(FIXTURE.read_bytes()))['polls']


def legal(state, color, tiles, action):
    """OpenHex's validators (engine.py) for the moves mandatory_move makes, on a seat-visible state."""
    pending = state.get('pendingAction') or {}
    kind = action['type']
    if kind == 'discardResources':
        hand = next(p for p in state['players'] if p['color'] == color)['hand']
        counts = action['resources']
        return (pending.get('type') == kind and sum(counts.values()) == pending['players'][color]
                and all(n > 0 and hand.get(r, 0) >= n for r, n in counts.items()))
    if state['currentPlayer'] != color:
        return False
    if kind == 'rollDice':
        return pending.get('type') == kind
    if kind == 'endTurn':
        return not pending and state.get('dice') is not None
    if kind == 'moveRobber':
        return (pending.get('type') == kind and action['location'] != state['board']['robberHex']
                and action['location'] in [t['hex'] for t in tiles])
    if kind == 'stealFromPlayer':
        return pending.get('type') == kind and action['target'] in pending['targets']
    return False


def test_mandatory_moves_come_from_the_seat_visible_state():
    fixture = polls()
    tiles = fixture[0]['state']['board']['tiles']
    robber, steal, discard, roll = (fixture[i]['state'] for i in (ROBBER, STEAL, DISCARD, -1))
    assert mandatory_move(roll, 'white', tiles) == [{'type': 'rollDice'}]
    rolled = {**roll, 'pendingAction': None, 'dice': {'die1': 2, 'die2': 3}}
    assert mandatory_move(rolled, 'white', tiles) == [{'type': 'endTurn'}]
    # white's hand is brick 3, wood 2, sheep 2, wheat 1, ore 1: the most-held first, ties in resource order
    assert mandatory_move(discard, 'white', tiles) == [{'type': 'discardResources',
                                                        'resources': {'brick': 2, 'wood': 1, 'sheep': 1}}]
    [move] = mandatory_move(robber, 'white', tiles)
    ours = {tuple(b['vertex'][k] for k in 'xyz') for key in ('settlements', 'cities')
            for b in robber['board'].get(key) or [] if b['player'] == 'white'}
    assert move['type'] == 'moveRobber' and not hex_vertices(move['location']) & ours
    assert mandatory_move(steal, 'white', tiles) == [{'type': 'stealFromPlayer', 'target': 'orange'}]
    for state in (roll, rolled, discard, robber, steal):
        assert legal(state, 'white', tiles, mandatory_move(state, 'white', tiles)[0])


def test_unsupported_transitions_are_refused_before_any_submission():
    fixture = polls()
    tiles = fixture[0]['state']['board']['tiles']
    roll, robber = fixture[-1]['state'], fixture[ROBBER]['state']
    refused = [
        {**roll, 'pendingAction': {'type': 'placeFreeRoad', 'remaining': 2}},
        {**roll, 'pendingAction': None, 'dice': None},
        {**roll, 'currentPlayer': 'blue'},
        {**robber, 'config': {**robber['config'], 'robberMode': 'friendly'}},
        {**robber, 'pendingAction': {'type': 'stealFromPlayer', 'targets': []}},
        {**roll, 'pendingAction': {'type': 'discardResources', 'players': {'white': 40}}},
    ]
    for state in refused:
        with pytest.raises(RuntimeError, match='unsupported placeholder transition'):
            mandatory_move(state, 'white', tiles)
    with pytest.raises(RuntimeError, match='unsupported placeholder transition'):
        mandatory_move(robber, 'white', [])


@pytest.mark.skipif(not client.REFERENCE.is_dir(), reason='requires the pinned OpenHex reference engine')
def test_post_roll_sevens_discard_and_rob_legally_on_the_reference_engine():
    """Four seats playing only mandatory_move after setup: every move OpenHex awaits is accepted."""
    table = client.LocalTable(16132614)
    while table.state.is_setup_phase:
        player = table.state.current_player
        table.state = table.engine.execute_action(table.state, table.engine.default_action(table.state, player)).state
    tiles = table.static_board()['board']['tiles']
    seen = dict.fromkeys(('rollDice', 'endTurn', 'discardResources', 'moveRobber', 'stealFromPlayer'), 0)
    sevens = 0
    while table.state.turn_number < 200 and not (sevens >= 3 and all(seen.values())):
        for color in table.actors():
            view = table.view(color)['state']
            [action] = mandatory_move(view, color, tiles)
            assert legal(view, color, tiles, action), (view['pendingAction'], action)
            result = table.submit(color, action)
            assert result['success'], (action, result['error'])
            seen[action['type']] += 1
            pending = (table.view(color)['state'].get('pendingAction') or {}).get('type')
            sevens += action['type'] == 'rollDice' and pending in ('discardResources', 'moveRobber')
    assert sevens >= 3 and all(seen.values()), (sevens, seen)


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
    polls = globals()['polls']()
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
        assert result['native_fallbacks'] == 0 and result['replay_mismatches'] == 0
        # Codex's probes (#440): pending moves injected on the stood-aside seat after its roll.
        tiles = polls[0]['state']['board']['tiles']
        for index in (ROBBER, STEAL, DISCARD):
            state = polls[index]['state']
            probe = worker.call({**last, 'events': [], 'sent': [], 'state': state})
            assert probe['placeholder_winner'] == 'RED'
            assert probe['actions'] == mandatory_move(state, 'white', tiles)
            assert legal(state, 'white', tiles, probe['actions'][0])
        assert probe['placeholder_fallbacks'] == 4
        with pytest.raises(RuntimeError, match='unsupported placeholder transition'):
            worker.call({**last, 'events': [], 'sent': [],
                         'state': {**last['state'], 'pendingAction': {'type': 'placeFreeRoad', 'remaining': 2}}})
    finally:
        worker.close()
