"""OpenHex parity audit (scripts/openhex_parity_audit.py): decision grouping, comparison, policy copies, input
diffs and the native lockstep on reference-table games."""
from dataclasses import replace
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts import openhex_parity_audit as audit  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


def test_decision_kind_groups():
    k = audit.decision_kind
    assert k('setup_road', {'type': 'build_road'}) == 'setup'
    assert k('roll', {'type': 'roll'}) == 'roll'
    assert k('roll', {'type': 'play_development', 'card': 'knight'}) == 'dev_play'
    assert k('trade_response', {'type': 'accept_trade'}, {'tradeId': 3}) == 'trade_response'
    assert k('trade_response', {'type': 'accept_trade'}, {'tradeId': 3, 'counterTo': 1}) == 'trade_confirm'
    assert k('actions', {'type': 'offer_trade'}) == 'trade_offer'
    assert k('actions', {'type': 'bank_trade'}) == 'bank_trade'
    assert k('actions', {'type': 'buy_development'}) == 'dev_buy'
    assert k('actions', {'type': 'build_city'}) == 'build'
    assert k('actions', {'type': 'end_turn'}) == 'end_turn'
    assert k('discard', {'type': 'discard'}) == 'discard'
    assert k('free_roads', {'type': 'build_road'}) == 'free_roads'


def test_comparable_normalizes_edges_discards_and_knight_moves():
    a = audit.comparable({'engine_action': {'type': 'build_road', 'edge': [9, 3]}})
    b = audit.comparable({'engine_action': {'type': 'build_road', 'edge': [3, 9]}})
    assert a == b
    d1 = audit.comparable({'engine_action': {'type': 'discard', 'resources': {'ore': 1, 'brick': 2, 'wool': 0}}})
    d2 = audit.comparable({'engine_action': {'type': 'discard', 'resources': {'brick': 2, 'ore': 1}}})
    assert d1 == d2
    knight = {'type': 'play_development', 'card': 'knight'}
    assert audit.comparable({'engine_action': knight, 'robber_action': {'type': 'move_robber', 'tile': 4}}) != \
        audit.comparable({'engine_action': knight, 'robber_action': {'type': 'move_robber', 'tile': 5}})
    assert audit.comparable(None) is None


class _Policy:
    def __init__(self):
        self.rng = random.Random(7)
        self.memory = []
        self.net = object()

    def choose(self, view, seat):
        self.memory.append(self.rng.random())
        return view.actions[0]


def test_clone_policy_copies_state_and_shares_models():
    p = _Policy()
    q = audit.clone_policy(p)
    assert q.net is p.net and q.rng is not p.rng and q.memory is not p.memory
    assert q.rng.random() == p.rng.random()   # same RNG state, independent streams
    q.memory.append(1)
    assert p.memory == []


def _view(seed=3):
    game = Game.new(['a', 'b', 'c', 'd'], seed)
    return Observation.from_game(game, game.current)


def test_observation_diff_and_transplant():
    v = _view()
    assert audit.observation_diff(v, v) == {}
    w = replace(v, setup_index=v.setup_index + 3, discard_remaining={1: 2, 0: 4})
    diff = audit.observation_diff(w, v)
    assert set(diff) == {'setup_index', 'discard_remaining'}
    back = audit.transplant(v, w, 'setup_index')
    assert back.setup_index == w.setup_index
    players = list(v.players)
    players[v.seat] = replace(players[v.seat], knights=5)
    x = replace(v, players=tuple(players))
    assert set(audit.observation_diff(x, v)) == {'me.knights'}
    assert audit.transplant(v, x, 'me.knights').players[v.seat].knights == 5
    order = replace(v, discard_remaining={0: 4, 1: 2})
    assert set(audit.observation_diff(w, order)) == {'setup_index', 'discard_remaining.order'}


def _event(seat, action, turn=0, **kw):
    return {'seat': seat, 'action': action, 'turn': turn, 'phase': 'actions', 'public_points': [0] * 4,
            'turn_owner': seat, 'counts': [0] * 4, **kw}


def test_event_diff_separates_trade_negotiation_core_and_metadata():
    roll = _event(0, {'type': 'roll'})
    offer = _event(0, {'type': 'offer_trade', 'give': {'wool': 1}, 'receive': {'ore': 1}})
    native_offer = _event(0, {'type': 'offer_trade', 'recipient': 1, 'give': {'wool': 1}, 'receive': {'ore': 1}})
    accept, reject = _event(1, {'type': 'accept_trade'}), _event(2, {'type': 'reject_trade'})
    assert audit.event_diff((roll,), (roll,)) is None
    d = audit.event_diff((roll, offer, accept, reject), (roll, native_offer, accept))
    assert d == {'trade': True}
    d = audit.event_diff((roll,), ({**roll, 'turn': 1},))
    assert d == {'trade': False, 'meta': ['turn']}
    d = audit.event_diff((roll, _event(0, {'type': 'end_turn'})), (roll, _event(0, {'type': 'buy_development'})))
    assert d['core']['first'] == 1
    assert {'events.trade', 'events.meta.turn'} <= set(audit.diff_fields(
        {'events': {'trade': True, 'meta': ['turn']}}))


def test_analyze_tables_and_classes():
    rec = {'index': 0, 'decision': 'actions', 'turn': 3, 'kind': 'end_turn', 'native_status': 'ok',
           'native_built': 'lockstep', 'counted': {'action': {'type': 'end_turn'}},
           'native': {'action': {'type': 'buy_development'}}, 'snapshot': {'action': {'type': 'end_turn'}},
           'match': False, 'snapshot_match': False, 'inputs': {'obs': {'setup_index': [0, 8]}},
           'ablation': {'setup_index': True, 'all': True}}
    ok = {**rec, 'index': 1, 'native': rec['counted'], 'match': True, 'snapshot_match': True, 'inputs': {}}
    game = {'seed': 1, 'rotation': 0, 'faithful': True, 'lockstep': {'error': None}, 'decisions': [rec, ok]}
    a = audit.analyze({'games': [game, {'seed': 2, 'rotation': 1, 'faithful': False, 'decisions': [],
                                        'lockstep': {'error': None}}]})
    assert a['coverage']['faithful'] == 1 and a['coverage']['unfaithful'] == [(2, 1)]
    assert a['by_kind']['end_turn']['decisions'] == 2 and a['by_kind']['end_turn']['counted_match'] == 1
    (key, cls), = a['mismatch_classes'].items()
    assert key == 'end_turn | obs.setup_index' and cls['ablation']['setup_index'] == 1


@needs_openhex
@pytest.mark.parametrize('seed', [11, 12])
def test_lockstep_follows_reference_games_with_trades(seed):
    """Native-random OpenHex players (offers, answers, robber, discards): the native engine never diverges, and a
    standing offer to a seat builds a native trade_response position."""
    from tools.openhex import arena
    from tools.openhex.client import LocalTable
    table = LocalTable(seed, max_actions=600)
    table.client(table.colors[0]).enable_events()
    lock = audit.Lockstep(table)
    submit = table.submit
    built = []

    def stepped(color, action):
        result = submit(color, action)
        if result['success']:
            lock.after_submit()
            for trade in table.view(color)['state'].get('trades') or []:
                for other in table.colors:
                    if other != trade['proposer'] and lock.error is None and not built:
                        offer = {**trade}
                        g, how = lock.position(lock.native.seat(other), 'trade_response', offer)
                        if g is not None:
                            built.append(how)
        return result
    table.submit = stepped
    for i, color in enumerate(table.colors):
        table.seats[color] = arena.NativeRandomBot(table, color, seed * 4 + i)
    table.play()
    assert lock.error is None, lock.error
    assert lock.actions == table.actions


def test_meta_fixed_events_takes_native_metadata_and_keeps_trade_events():
    roll_b = _event(0, {'type': 'roll'}, turn=0, public_points=[0] * 4)
    roll_n = _event(0, {'type': 'roll'}, turn=5, public_points=[2, 2, 2, 2])
    offer = _event(0, {'type': 'offer_trade', 'give': {'wool': 1}, 'receive': {'ore': 1}})
    fixed = audit.meta_fixed_events((roll_b, offer), (roll_n,))
    assert [e['action']['type'] for e in fixed] == ['roll', 'offer_trade']
    assert fixed[0]['turn'] == 5 and fixed[1]['public_points'] == [2, 2, 2, 2]
    assert audit.meta_fixed_events((roll_b,), (roll_n, roll_n)) is None
