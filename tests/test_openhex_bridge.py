"""OpenHex bridge: board mapping, reconstruction legality in the reference engine, the hidden-
information boundary, trade mapping, the seat driver / daemon loop, and full local games.

The pure-mapping tests run from ``tests/fixtures/openhex/standard_board.json``. Everything that
plays the pinned reference engine skips when ``runs/external/openhex`` is absent
(``scripts/openhex_build.py`` fetches it). No test makes a network call.
"""
import copy
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from catan_ai.bots import HeuristicBot  # noqa: E402
from tools.openhex.board import (BoardMappingError, cube, engine_board, openhex_board_from_engine,  # noqa: E402
                                 point)
from tools.openhex.client import REFERENCE, SeatDriver, replay  # noqa: E402
from tools.openhex.decide import Bridge, openhex_allowed  # noqa: E402
from tools.openhex.state import (OPPONENT_KEYS, SnapshotError, pending_decision, public_view,  # noqa: E402
                                 reconstruct)

HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
needs_reference = pytest.mark.skipif(not HAVE_REFERENCE,
                                     reason='runs/external/openhex absent (scripts/openhex_build.py)')
FIXTURE = json.loads((ROOT / 'tests' / 'fixtures' / 'openhex' / 'standard_board.json').read_text())['board']

# SPEC.md section 14 (4-player standard board): ring 0, ring 1, ring 2.
SPEC_HEXES = {(0, 0, 0), (1, -1, 0), (1, 0, -1), (0, 1, -1), (-1, 1, 0), (-1, 0, 1), (0, -1, 1),
              (2, -2, 0), (2, -1, -1), (2, 0, -2), (1, 1, -2), (0, 2, -2), (-1, 2, -1), (-2, 2, 0),
              (-2, 1, 1), (-2, 0, 2), (-1, -1, 2), (0, -2, 2), (1, -2, 1)}
DECISION_TYPES = {'setup_settlement', 'setup_road', 'roll', 'actions', 'free_roads', 'robber', 'steal',
                  'discard', 'trade_response'}


# ------------------------------------------------------------------------------------- helpers
class GreedyRandom:
    """Random over OUR legal actions with a build preference, plus one random offer per turn."""
    needs_history = False

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.last = None

    def choose(self, view, seat):
        acts = list(view.actions)
        for kind in ('build_city', 'build_settlement', 'buy_development', 'play_development', 'build_road',
                     'bank_trade'):
            options = [a for a in acts if a['type'] == kind]
            if options and self.rng.random() < 0.8:
                return self.rng.choice(options)
        if view.phase == 'actions' and self.last != view.turn and self.rng.random() < 0.3:
            hand = view.players[seat].resources
            held = [r for r, n in hand.items() if n]
            if held:
                self.last = view.turn
                give = self.rng.choice(held)
                want = self.rng.choice([r for r in hand if r != give])
                return {'type': 'offer_trade', 'recipient': self.rng.choice([s for s in range(4) if s != seat]),
                        'give': {give.value: 1}, 'receive': {want.value: 1}}
        return self.rng.choice(acts)


def _key_tiles(board):
    return sorted((cube(t['hex']), t['terrain'], t.get('number')) for t in board['tiles'])


def _key_ports(board):
    return sorted((tuple(sorted(cube(v) for v in p['edge'])), p['rate'], p.get('resource')) for p in board['ports'])


def _image(board, f):
    """The board under a cube-coordinate symmetry ``f`` (applied to hexes and vertices alike)."""
    return {'tiles': [{**t, 'hex': point(f(cube(t['hex'])))} for t in board['tiles']],
            'ports': [{**p, 'edge': [point(f(cube(v))) for v in p['edge']]} for p in board['ports']],
            'robberHex': point(f(cube(board['robberHex'])))}


def _table_game(seed, factory=GreedyRandom, driver_cls=SeatDriver, config=None, record=None):
    from tools.openhex.client import LocalTable
    table = LocalTable(seed, config=config)
    drivers = {}
    for i, color in enumerate(table.colors):
        game_id = f't{seed}-{color}'
        rec = (record / game_id) if record else None
        driver = driver_cls(table.client(color), Bridge(factory=factory, seed=seed * 4 + i), game_id, record_dir=rec)
        table.seats[color] = drivers[color] = driver
    return table, drivers


# ------------------------------------------------------------------- (a) board mapping
def test_fixture_is_the_spec_standard_layout():
    assert {cube(t['hex']) for t in FIXTURE['tiles']} == SPEC_HEXES
    assert len(FIXTURE['ports']) == 9


def test_standard_board_maps_one_to_one_and_round_trips():
    board, m = engine_board(FIXTURE)
    assert (len(m.hex_to_tile), len(m.vertex_to_engine), len(m.edge_to_engine), len(board.ports)) == (19, 54, 72, 9)
    assert len(set(m.vertex_to_engine.values())) == 54 and len(set(m.edge_to_engine.values())) == 72
    back = openhex_board_from_engine(board, m)
    assert _key_tiles(back) == _key_tiles(FIXTURE)
    assert _key_ports(back) == _key_ports(FIXTURE)
    # A hex's six corners are exactly its engine tile's vertices; numbers and terrain carried.
    for t in FIXTURE['tiles']:
        tile = board.tiles[m.hex_to_tile[cube(t['hex'])]]
        assert tile.number == t.get('number')


@pytest.mark.parametrize('name,f', [
    ('rot120', lambda c: (c[1], c[2], c[0])), ('rot240', lambda c: (c[2], c[0], c[1])),
    ('reflect_yz', lambda c: (c[0], c[2], c[1])), ('reflect_xy', lambda c: (c[1], c[0], c[2])),
    ('reflect_xz', lambda c: (c[2], c[1], c[0]))])
def test_symmetric_images_map_one_to_one(name, f):
    image = _image(FIXTURE, f)
    board, m = engine_board(image)
    back = openhex_board_from_engine(board, m)
    assert _key_tiles(back) == _key_tiles(image)
    assert _key_ports(back) == _key_ports(image)


def test_non_standard_layouts_are_refused():
    broken = copy.deepcopy(FIXTURE)
    broken['tiles'][0]['hex'] = {'x': 3, 'y': -3, 'z': 0}
    with pytest.raises(BoardMappingError):
        engine_board(broken)
    missing = copy.deepcopy(FIXTURE)
    missing['ports'] = missing['ports'][:8]
    with pytest.raises(BoardMappingError):
        engine_board(missing)


@needs_reference
@pytest.mark.parametrize('seed', range(20))
def test_random_reference_boards_map_and_round_trip(seed):
    from tools.openhex.client import LocalTable
    table = LocalTable(seed)
    static = table.static_board()['board']
    board, m = engine_board(static)
    assert (len(m.hex_to_tile), len(m.vertex_to_engine), len(m.edge_to_engine), len(board.ports)) == (19, 54, 72, 9)
    back = openhex_board_from_engine(board, m)
    assert _key_tiles(back) == _key_tiles(static)
    assert _key_ports(back) == _key_ports(static)
    desert = next(i for i, t in enumerate(board.tiles) if t.number is None)
    assert m.tile_to_hex[desert] == cube(static['robberHex'])


# -------------------------------------------- (b) reconstruction legality in the reference engine
def _parse(action, color):
    from openhex.json_codec import _action_from_json, normalize_action_fields
    d = normalize_action_fields(action)
    d['player'] = color
    return _action_from_json(d)


class _FirstRobber:
    needs_history = False

    def __init__(self, rng):
        self.rng = rng

    def choose(self, view, seat):
        return self.rng.choice(list(view.actions))


def _openhex_valid_sets(table, color, decision):
    """OpenHex-valid placements/targets for this seat, by scanning the reference engine."""
    oh = table.oh
    s, engine = table.state, table.engine
    me = oh.PlayerColor(color)
    A = lambda t, **kw: oh.Action(type=t, player=me, **kw)
    ok = lambda a: engine._validate(s, a) is None
    vertices = {v for t in s.board.tiles for v in t.location.vertices()}
    edges = {e for t in s.board.tiles for e in t.location.edges()}
    out = {}
    if decision == 'setup_settlement':
        out['vertices'] = {v for v in vertices if ok(A('placeInitialSettlement', vertex=v))}
    elif decision == 'setup_road':
        out['edges'] = {e for e in edges if ok(A('placeInitialRoad', vertices=e.vertices))}
    elif decision == 'free_roads':
        out['edges'] = {e for e in edges if ok(A('placeFreeRoad', vertices=e.vertices))}
    elif decision == 'robber':
        out['hexes'] = {t.location for t in s.board.tiles if ok(A('moveRobber', location=t.location))}
    elif decision == 'steal':
        out['targets'] = {c.value for c in s.pending_action.targets}
    elif decision == 'actions':
        out['settlements'] = {v for v in vertices if ok(A('buildSettlement', vertex=v))}
        out['cities'] = {v for v in vertices if ok(A('buildCity', vertex=v))}
        out['roads'] = {e for e in edges if ok(A('buildRoad', vertices=e.vertices))}
        out['rates'] = {r.value: s.board.best_trade_rate(me, r) for r in oh.Resource}
        out['buy'] = ok(A('buyDevCard'))
    if decision in ('actions', 'roll'):
        R = list(oh.Resource)
        out['monopoly'] = {r.value for r in R if ok(A('playMonopoly', resource=r))}
        out['yop'] = {tuple(sorted((a.value, b.value))) for a in R for b in R
                      if ok(A('playYearOfPlenty', resources=[a, b]))}
        out['knight'] = any(ok(A('playKnight', location=t.location)) for t in s.board.tiles)
        out['road_building'] = ok(A('playRoadBuilding'))
    return out


def _check_legal_sets(table, color, decision, obs, ctx, allowed):
    from tools.openhex.board import RESOURCE_NAME
    m = ctx['board_map']
    e2v, e2e, t2h = m.engine_to_vertex, m.engine_to_edge, m.tile_to_hex
    want = _openhex_valid_sets(table, color, decision)
    cube_of = lambda v: (v.x, v.y, v.z)
    edge_of = lambda e: (cube_of(e.v1), cube_of(e.v2))
    of = lambda kind: [a for a in allowed if a['type'] == kind]
    if 'vertices' in want:
        assert {e2v[a['vertex']] for a in of('build_settlement')} == {cube_of(v) for v in want['vertices']}
    if 'edges' in want:
        assert {e2e[tuple(a['edge'])] for a in of('build_road')} == {edge_of(e) for e in want['edges']}
    if 'hexes' in want:
        assert {t2h[a['tile']] for a in of('move_robber')} == {cube_of(h) for h in want['hexes']}
    if 'targets' in want:
        assert {ctx['seats'].color(a['victim']) for a in of('steal')} == want['targets']
    if 'settlements' in want:
        assert {e2v[a['vertex']] for a in of('build_settlement')} == {cube_of(v) for v in want['settlements']}
        assert {e2v[a['vertex']] for a in of('build_city')} == {cube_of(v) for v in want['cities']}
        assert {e2e[tuple(a['edge'])] for a in of('build_road')} == {edge_of(e) for e in want['roads']}
        assert {RESOURCE_NAME[r]: n for r, n in obs.rates.items()} == want['rates']
        assert bool(of('buy_development')) == want['buy']
    if 'monopoly' in want:
        dev = of('play_development')
        assert {RESOURCE_NAME[RESOURCE_BY_VALUE[a['resource']]] for a in dev if a['card'] == 'monopoly'} == want['monopoly']
        assert {tuple(sorted(RESOURCE_NAME[RESOURCE_BY_VALUE[r]] for r in a['resources']))
                for a in dev if a['card'] == 'year_of_plenty'} == want['yop']
        assert any(a['card'] == 'knight' for a in dev) == want['knight']
        assert any(a['card'] == 'road_building' for a in dev) == want['road_building']


def _resource_by_value():
    from catan_ai.engine import Resource
    return {r.value: r for r in Resource}


RESOURCE_BY_VALUE = _resource_by_value()


def _make_probe(seen, cap=25, rate=0.1):
    class ProbeDriver(SeatDriver):
        def act(self, state, me, decision, offer):
            n = seen.setdefault(decision, 0)
            if n < cap or random.Random(hash((self.game_id, self.stats['decisions']))).random() < rate:
                seen[decision] = n + 1
                _probe(self.client.table, state, me, decision, offer, self.board())
            super().act(state, me, decision, offer)
    return ProbeDriver


def _probe(table, state, me, decision, offer, board):
    game, obs, ctx = reconstruct(state, me, board, decision=decision, offer=offer)
    assert obs.phase == decision and obs.seat == ctx['seat']
    allowed = openhex_allowed(obs, ctx, game)
    assert allowed, decision
    bridge = Bridge(factory=lambda seed: _FirstRobber(random.Random(seed)))
    policy = bridge.policy_for('probe')
    if decision == 'discard':
        reply = bridge.decide(state, me, board, game_id='probe', decision=decision, offer=offer)
        result = table.engine.execute_action(table.state, _parse(reply['action'], me))
        assert result.success, (reply, result.error)
        return
    _check_legal_sets(table, me, decision, obs, ctx, allowed)
    for a in allowed:
        out = bridge._translate(a, copy.deepcopy(game), policy, ctx['seat'], ctx)
        result = table.engine.execute_action(table.state, _parse(out['action'], me))
        assert result.success, (decision, a, out['action'], result.error)


@needs_reference
def test_every_translated_legal_action_is_accepted_by_the_reference_engine():
    seen = {}
    for seed in range(6):
        table, drivers = _table_game(100 + seed, driver_cls=_make_probe(seen))
        table.play()
        assert sum(d.stats['rejected'] for d in drivers.values()) == 0
    assert set(seen) == DECISION_TYPES, seen


@needs_reference
def test_friendly_robber_mode_is_respected():
    seen = {}
    for seed in range(2):
        table, drivers = _table_game(200 + seed, driver_cls=_make_probe(seen, cap=200, rate=1.0),
                                     config={'robber_mode': 'friendly'})
        table.play()
        assert sum(d.stats['rejected'] for d in drivers.values()) == 0
    assert seen.get('robber', 0) > 0


# -------------------------------------------------------------- (c) hidden-information boundary
def _sample_views(seed, limit=60):
    """(filtered state, our color, decision, offer, static board) at decision points of one local game."""
    rows = []

    class Recorder(SeatDriver):
        def act(self, state, me, decision, offer):
            if len(rows) < limit:
                rows.append((copy.deepcopy(state), me, decision, offer, self.board()))
            super().act(state, me, decision, offer)
    table, _ = _table_game(seed, driver_cls=Recorder)
    table.play()
    return rows


def _scramble_opponents(state, me, rng):
    out = copy.deepcopy(state)
    names = ['wood', 'brick', 'sheep', 'wheat', 'ore']
    cards = ['knight', 'victoryPoint', 'roadBuilding', 'yearOfPlenty', 'monopoly']
    for p in out['players']:
        if p['color'] != me:
            p['hand'] = {n: rng.randrange(6) for n in names}
            p['devCards'] = {c: rng.randrange(3) for c in cards}
            p['devCardsBoughtThisTurn'] = {rng.choice(cards): 1}
            p['victoryPoints'] = rng.randrange(12)
    return out


@needs_reference
def test_opponent_hands_never_reach_the_observation_or_policy():
    rng = random.Random(5)
    rows = _sample_views(300)
    assert len(rows) >= 40
    assert {r[2] for r in rows} >= {'setup_settlement', 'setup_road', 'roll', 'actions'}
    for state, me, decision, offer, board in rows:
        _, base, _ = reconstruct(state, me, board, decision=decision, offer=offer)
        for _ in range(3):
            leaked = _scramble_opponents(state, me, rng)
            _, obs, _ = reconstruct(leaked, me, board, decision=decision, offer=offer)
            assert obs == base
            a = HeuristicBot(random.Random(1)).choose(obs, obs.seat)
            b = HeuristicBot(random.Random(1)).choose(base, base.seat)
            assert a == b
        for seat, view in enumerate(base.players):
            if seat != base.seat:
                assert view.resources is None and view.development is None and view.development_turns is None
        for p in public_view(state, me)['players']:
            if p['color'] != me:
                assert set(p) <= OPPONENT_KEYS
        # Our own hand does reach the observation (the boundary is not vacuous).
        own = copy.deepcopy(state)
        mine = next(p for p in own['players'] if p['color'] == me)
        if decision == 'actions' and sum(mine.get('hand', {}).values()):
            name = next(k for k, v in mine['hand'].items() if v)
            mine['hand'][name] -= 1
            own['bank'][name] += 1
            _, changed, _ = reconstruct(own, me, board, decision=decision, offer=offer)
            assert changed.players[base.seat].resources != base.players[base.seat].resources


@needs_reference
def test_unfiltered_state_is_refused():
    from openhex.json_codec import convert_state_field_names, to_json
    from tools.openhex.client import LocalTable
    table = LocalTable(7)
    raw = convert_state_field_names(to_json(table.state))
    me = table.colors[0]
    with pytest.raises(SnapshotError, match='not a filtered player view'):
        reconstruct(raw, me, table.static_board()['board'])
    view = table.view(me)['state']
    game, obs, ctx = reconstruct(view, me, table.static_board()['board'])
    assert obs.phase == 'setup_settlement'


def test_synthetic_hand_estimates_fold_to_hand_size_over_five():
    from catan_ai.card_planner import resource_estimates
    from catan_ai.engine import RESOURCES
    from tools.openhex.state import Seats, synthetic_events
    view = {'_me': 'red', 'currentPlayer': 'red', 'devCardDeck': {'remaining': 23},
            'players': [{'color': 'red', 'hand': {'wood': 2, 'ore': 1}}, {'color': 'blue', 'handSize': 5},
                        {'color': 'white', 'handSize': 0}, {'color': 'orange', 'handSize': 3}]}
    seats = Seats(['red', 'blue', 'white', 'orange'])
    events = synthetic_events(view, seats, 4, {'blue': [1, 3]})
    estimates = resource_estimates(events)
    assert sum(estimates[1].values()) == pytest.approx(5) and sum(estimates[3].values()) == pytest.approx(3)
    assert all(v == pytest.approx(1.0) for v in estimates[1].values())
    assert sum(estimates[0].values()) == pytest.approx(3)
    kinds = [e['action']['type'] for e in events]
    assert kinds.count('accept_trade') == 1 and kinds.count('reject_trade') == 2
    assert kinds.count('buy_development') == 2 and len(RESOURCES) == 5


# ------------------------------------------------------------------------- (d) trade mapping
def _trade_state(trades, current='red', me='blue', pending=None, dice=True):
    return {'currentPlayer': current, 'turnOrder': ['red', 'blue', 'white', 'orange'],
            'pendingAction': pending, 'dice': {'die1': 3, 'die2': 4} if dice else None, 'trades': trades,
            'players': []}


def test_pending_decision_offers_and_counters():
    offer = {'tradeId': 3, 'proposer': 'red', 'offering': {'wood': 1}, 'requesting': {'ore': 2},
             'accepting': [], 'rejected': [], 'counterTo': None}
    decision, got = pending_decision(_trade_state([offer]), 'blue')
    assert decision == 'trade_response' and got['tradeId'] == 3 and got['proposer'] == 'red'
    assert pending_decision(_trade_state([offer]), 'blue', answered={3}) == (None, None)
    assert pending_decision(_trade_state([dict(offer, rejected=['blue'])]), 'blue') == (None, None)
    assert pending_decision(_trade_state([dict(offer, accepting=['blue'])]), 'blue') == (None, None)
    # The proposer (current player) is not asked about its own offer.
    assert pending_decision(_trade_state([offer], me='red'), 'red') == ('actions', None)
    # A counter-offer made to us on our turn.
    counter = {'tradeId': 4, 'proposer': 'white', 'offering': {'ore': 1}, 'requesting': {'wood': 2},
               'accepting': [], 'rejected': [], 'counterTo': 3}
    decision, got = pending_decision(_trade_state([offer, counter], me='red'), 'red')
    assert decision == 'trade_response' and got['tradeId'] == 4 and got['counterTo'] == 3
    # Another seat's counter-offer is not ours to answer.
    assert pending_decision(_trade_state([counter]), 'blue') == (None, None)
    # Discards come first and are owed while not current.
    disc = _trade_state([], pending={'type': 'discardResources', 'players': {'blue': 4}})
    assert pending_decision(disc, 'blue') == ('discard', None)
    assert pending_decision(disc, 'white') == (None, None)


@needs_reference
def test_trade_translation_against_the_reference_engine():
    """propose -> proposeTrade; accept/reject an offer; take a counter-offer with confirmTrade."""
    from tools.openhex.client import LocalTable

    class Scripted:
        needs_history = False

        def __init__(self, action):
            self.action = action

        def choose(self, view, seat):
            return self.action(view, seat)

    table, drivers = _table_game(400)
    # Play until the first main-phase decision of the first seat with a card in hand.
    while True:
        actor = table.actors()[0]
        s = table.state
        if (not s.is_setup_phase and s.dice is not None and s.pending_action is None
                and len(s.get_player(s.current_player).hand) >= 1):
            break
        table.seats[actor].step()
    current = table.state.current_player.value
    view = table.view(current)['state']
    board = table.static_board()['board']
    hand = {k: v for k, v in next(p for p in view['players'] if p['color'] == current)['hand'].items() if v}
    give = next(iter(hand))
    want = next(r for r in ('ore', 'wheat', 'sheep', 'brick', 'wood') if r != give)
    from tools.openhex.board import RESOURCE
    offer_action = {'type': 'offer_trade', 'recipient': 2, 'give': {RESOURCE[give].value: 1},
                    'receive': {RESOURCE[want].value: 1}}
    bridge = Bridge(factory=lambda seed: Scripted(lambda v, s: offer_action))
    reply = bridge.decide(view, current, board, game_id='trade')
    assert reply['action'] == {'type': 'proposeTrade', 'offering': {give: 1}, 'requesting': {want: 1}}
    order = view['turnOrder']
    assert reply['recipient'] == order[(order.index(current) + 2) % 4]
    assert table.submit(current, reply['action'])['success']
    trade_id = table.state.trades[-1].trade_id
    other = order[(order.index(current) + 1) % 4]
    other_view = table.view(other)['state']
    decision, offer = pending_decision(other_view, other)
    assert decision == 'trade_response' and offer['tradeId'] == trade_id
    _, obs, ctx = reconstruct(other_view, other, board, decision=decision, offer=offer)
    assert obs.trade_offer == {'owner': ctx['seats'].engine(current), 'recipient': ctx['seat'],
                               'give': {RESOURCE[give].value: 1}, 'receive': {RESOURCE[want].value: 1}}
    reject = Bridge(factory=lambda seed: Scripted(lambda v, s: {'type': 'reject_trade'}))
    reply = reject.decide(other_view, other, board, game_id='t', decision=decision, offer=offer)
    assert reply['action'] == {'type': 'rejectTrade', 'tradeId': trade_id}
    assert table.submit(other, reply['action'])['success']
    # A counter-offer from a third seat (given the card it offers), taken by the current player.
    oh = table.oh
    third = order[(order.index(current) + 3) % 4]
    third_player = table.state.get_player(oh.PlayerColor(third))
    third_player.hand[oh.Resource(want)] = third_player.hand.get(oh.Resource(want), 0) + 1
    table.state.bank[oh.Resource(want)] -= 1
    third_give, third_want = want, give
    counter = {'type': 'proposeTrade', 'counterTo': trade_id, 'offering': {third_give: 1}, 'requesting': {third_want: 1}}
    assert table.submit(third, counter)['success'], table.log[-1]
    cur_view = table.view(current)['state']
    decision, offer = pending_decision(cur_view, current)
    assert decision == 'trade_response' and offer['counterTo'] == trade_id
    accept = Bridge(factory=lambda seed: Scripted(lambda v, s: next(a for a in v.actions if a['type'] == 'accept_trade')))
    reply = accept.decide(cur_view, current, board, game_id='t', decision=decision, offer=offer)
    assert reply['action'] == {'type': 'confirmTrade', 'tradeId': offer['tradeId']}
    before = dict(table.state.get_player(oh.PlayerColor(current)).hand)
    assert table.submit(current, reply['action'])['success'], table.log[-1]
    after = table.state.get_player(oh.PlayerColor(current)).hand
    assert after.get(oh.Resource(third_give), 0) == before.get(oh.Resource(third_give), 0) + 1
    del LocalTable


class _FakeClient:
    """A scripted ladder client: a state machine over minimal filtered states (no engine)."""

    def __init__(self, scenario, me='red'):
        self.me, self.scenario = me, scenario
        self.state = _trade_state([], current=me, me=me)
        self.status = 'active'
        self.submitted, self.sleeps = [], 0

    def get_state(self, game_id):
        return {'game': {'status': self.status}, 'state': copy.deepcopy(self.state), 'your_color': self.me}

    def get_board(self, game_id):
        return {'board': FIXTURE}

    def submit_action(self, game_id, action, duration_ms=None):
        self.submitted.append(action)
        kind = action['type']
        if kind == 'proposeTrade':
            self.state['trades'] = [{'tradeId': 7, 'proposer': self.me, 'offering': action['offering'],
                                     'requesting': action['requesting'], 'accepting': [], 'rejected': [],
                                     'counterTo': None}]
        elif kind in ('confirmTrade', 'cancelTrade'):
            self.state['trades'] = []
        elif kind == 'endTurn':
            self.status = 'completed'
        return {'success': True, 'events': [], 'error': None}

    def sleep(self, seconds):
        self.sleeps += 1
        trades = self.state['trades']
        if trades:
            answer = self.scenario(self.sleeps)
            if answer == 'closed':
                self.state['trades'] = []
            else:
                trades[0]['accepting'], trades[0]['rejected'] = answer


class _StubBridge:
    policy_name, seed = 'stub', 0

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def decide(self, state, me, board, **kw):
        self.calls.append(kw)
        return dict(self.replies.pop(0), think_ms=1.0)

    def end_game(self, game_id):
        pass


OFFER = {'decision': 'actions', 'action': {'type': 'proposeTrade', 'offering': {'wood': 1}, 'requesting': {'ore': 1}},
         'recipient': 'white', 'engine_action': {'type': 'offer_trade'}}


@pytest.mark.parametrize('scenario,follow', [
    (lambda i: (['white'], []), {'type': 'confirmTrade', 'tradeId': 7, 'partner': 'white'}),
    (lambda i: (['blue'], ['white', 'orange']), {'type': 'confirmTrade', 'tradeId': 7, 'partner': 'blue'}),
    (lambda i: ([], ['white']) if i < 3 else (['orange'], ['white']), {'type': 'confirmTrade', 'tradeId': 7, 'partner': 'orange'}),
    (lambda i: ([], []), {'type': 'cancelTrade', 'tradeId': 7}),
    (lambda i: 'closed', None),
])
def test_offer_flow_confirms_with_recipient_then_any_accepter_else_cancels(scenario, follow, tmp_path):
    client = _FakeClient(scenario)
    bridge = _StubBridge([OFFER])
    driver = SeatDriver(client, bridge, 'g', record_dir=tmp_path / 'g', poll=0.5, offer_wait=5.0)
    assert driver.step() == 'acted'
    assert client.submitted[0]['type'] == 'proposeTrade'
    assert client.submitted[1:] == ([follow] if follow else [])
    assert client.sleeps <= 10
    assert driver.stats['offers'] == 1 and driver.stats['rejected'] == 0


# --------------------------------------------------------------- (4) daemon loop, fake client
class _FakeLadder(_FakeClient):
    def __init__(self, states):
        super().__init__(lambda i: ([], []))
        self.states = states
        self.queue = []
        self.active_calls = 0

    def active_games(self):
        self.active_calls += 1
        return [] if self.active_calls == 1 else ([{'id': 'g1'}] if self.status == 'active' else [])

    def join_queue(self, mode):
        self.queue.append(('join', mode))
        return 200

    def leave_queue(self, mode):
        self.queue.append(('leave', mode))
        return 200

    def get_state(self, game_id):
        if self.states:
            self.state = self.states[0]
        return super().get_state(game_id)

    def submit_action(self, game_id, action, duration_ms=None):
        if self.states:
            self.submitted.append(action)
            self.states.pop(0)
            if not self.states:
                self.status = 'completed'
            return {'success': action['type'] != 'bad', 'events': [], 'error': None if action['type'] != 'bad' else 'no'}
        return super().submit_action(game_id, action, duration_ms)


def test_daemon_loop_answers_discards_and_offers_while_not_current(tmp_path):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_daemon
    offer = {'tradeId': 9, 'proposer': 'blue', 'offering': {'wood': 1}, 'requesting': {'ore': 1},
             'accepting': [], 'rejected': [], 'counterTo': None}
    states = [
        _trade_state([], current='blue', me='red', pending={'type': 'discardResources', 'players': {'red': 4}}),
        _trade_state([offer], current='blue', me='red'),
        _trade_state([], current='red', me='red', pending={'type': 'rollDice'}, dice=False),
    ]
    client = _FakeLadder(states)
    replies = [{'decision': 'discard', 'action': {'type': 'discardResources', 'resources': {'wood': 4}}},
               {'decision': 'trade_response', 'action': {'type': 'acceptTrade', 'tradeId': 9},
                'engine_action': {'type': 'accept_trade'}},
               {'decision': 'roll', 'action': {'type': 'rollDice'}, 'engine_action': {'type': 'roll'}}]
    bridge = _StubBridge(replies)
    played = openhex_daemon.run(client, bridge, games=1, records=tmp_path, queue_poll=0, poll=0, log=lambda *_: None)
    assert [a['type'] for a in client.submitted] == ['discardResources', 'acceptTrade', 'rollDice']
    assert [c['decision'] for c in bridge.calls] == ['discard', 'trade_response', 'roll']
    assert bridge.calls[1]['offer']['tradeId'] == 9
    assert client.queue == [('join', '4p'), ('leave', '4p')]
    assert len(played) == 1 and played[0]['stats']['rejected'] == 0
    rec = tmp_path / 'g1'
    for name in ('meta.json', 'board.json', 'decisions.jsonl', 'submits.jsonl', 'summary.json'):
        assert (rec / name).exists(), name
    assert len((rec / 'decisions.jsonl').read_text().splitlines()) == 3


def test_driver_retries_a_refused_action_with_it_banned(tmp_path):
    state = _trade_state([], current='red', me='red')

    class Refusing(_FakeClient):
        def submit_action(self, game_id, action, duration_ms=None):
            self.submitted.append(action)
            if action['type'] == 'buildRoad':
                return {'success': False, 'error': 'Edge occupied', 'events': []}
            self.status = 'completed'
            return {'success': True, 'error': None, 'events': []}
    client = Refusing(None)
    client.state = state
    road = {'decision': 'actions', 'action': {'type': 'buildRoad', 'edge': []},
            'engine_action': {'type': 'build_road', 'edge': [1, 2]}}
    end = {'decision': 'actions', 'action': {'type': 'endTurn'}, 'engine_action': {'type': 'end_turn'}}
    bridge = _StubBridge([road, end])
    driver = SeatDriver(client, bridge, 'g', record_dir=tmp_path)
    driver.step()
    assert [a['type'] for a in client.submitted] == ['buildRoad', 'endTurn']
    assert bridge.calls[1]['banned'] == ['{"edge": [1, 2], "type": "build_road"}']
    assert driver.stats['rejected'] == 1


# ------------------------------------------- ladder-client boundary (Codex HOLD @0fb1145, #89)
BANK = {'decision': 'actions', 'action': {'type': 'bankTrade', 'giving': {'wood': 4}, 'receiving': {'ore': 1}},
        'engine_action': {'type': 'bank_trade'}}


class _LossyLadder(_FakeClient):
    """Commits (or drops) a write and then loses the reply; keeps the server's action log."""

    def __init__(self, commit):
        super().__init__(None, me='red')
        self.commit, self.log = commit, []

    def get_state(self, game_id):
        gs = super().get_state(game_id)
        gs['game']['players'] = [{'color': 'red', 'botId': 'bot-red'}, {'color': 'blue', 'botId': 'bot-blue'}]
        return gs

    def submit_action(self, game_id, action, duration_ms=None):
        self.submitted.append(action)
        if self.commit:
            self.log.append({'bot_id': 'bot-red', 'action': dict(action, player='red'), 'success': True})
        return {'success': None, 'ambiguous': True, 'error': 'TimeoutError: lost reply', 'events': []}

    def action_log(self, game_id):
        return list(self.log)


def test_ladder_client_sends_a_write_once_and_reports_a_lost_reply(monkeypatch):
    from tools.openhex import client as oh_client
    calls = []

    def lost(request, timeout=None):
        calls.append(request.get_method())
        raise TimeoutError('read timed out')
    monkeypatch.setattr(oh_client.urllib.request, 'urlopen', lost)
    monkeypatch.setattr(oh_client.time, 'sleep', lambda s: None)
    result = oh_client.LadderClient('key').submit_action('g', {'type': 'bankTrade'})
    assert calls == ['POST'] and result['ambiguous'] and result['success'] is None


@pytest.mark.parametrize('server_entry', ['ours', 'auto', 'none'])
def test_a_lost_reply_is_never_resent_and_leaves_the_game_unverified(server_entry):
    # Codex HOLD @a2fbb1a: whether the log then shows our move, a server auto-move that looks the same, or
    # nothing, the driver cannot attribute it; it sends once, waits out the settle window, and the audit
    # refuses to call the game clean.
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_daemon
    client = _LossyLadder(commit=server_entry != 'none')
    bridge = _StubBridge([BANK])
    driver = SeatDriver(client, bridge, 'g')
    driver.settle_s = 3
    driver.step()
    assert client.submitted == [BANK['action']] and len(bridge.calls) == 1
    assert client.sleeps == 3 and driver.stats['rejected'] == 0 and driver.landed == []
    audit = driver.audit()
    assert audit['log_verified'] is False and audit['timeouts'] is None
    stats = dict(driver.stats, **audit, end_reason='completed')
    assert openhex_daemon._summary(stats)['healthy'] is False


@pytest.mark.parametrize('status,finished', [(500, True), (502, False), (503, False), (504, False)])
def test_ladder_client_marks_only_a_500_reply_as_finished(monkeypatch, status, finished):
    import io
    from tools.openhex import client as oh_client

    def fail(request, timeout=None):
        raise oh_client.urllib.error.HTTPError(request.full_url, status, 'err', {}, io.BytesIO(b'{}'))
    monkeypatch.setattr(oh_client.urllib.request, 'urlopen', fail)
    monkeypatch.setattr(oh_client.time, 'sleep', lambda s: None)
    result = oh_client.LadderClient('key').submit_action('g', {'type': 'rejectTrade', 'tradeId': 1})
    assert result['ambiguous'] and result['success'] is None and result['finished'] is finished


def test_a_500_reply_is_re_read_at_once_and_still_unverified(tmp_path):
    # R14 7488e74d560b461b seq 73 / T9 07d3daf707014b6d seq 31: a trade write answered HTTP 500. The request is
    # over, so the driver never resends it, does not sit out the 65 s settle window (which outlasts the
    # 60 s turn deadline), and the game stays unverified for the health bar.
    class Erroring(_LossyLadder):
        def submit_action(self, game_id, action, duration_ms=None):
            self.submitted.append(action)
            return {'success': None, 'ambiguous': True, 'finished': True, 'error': 'HTTP 500 {}', 'events': []}
    client = Erroring(commit=False)
    driver = SeatDriver(client, _StubBridge([BANK]), 'g', record_dir=tmp_path)
    driver.step()
    assert client.submitted == [BANK['action']] and client.sleeps == 0 and driver.landed == []
    assert driver.stats['ambiguous_writes'] == 1 and driver._settle_until == 0
    assert driver.audit()['log_verified'] is False and _healthy(driver) is False
    rows = [json.loads(x) for x in (tmp_path / 'submits.jsonl').read_text().splitlines()]
    assert rows[-1]['ambiguous'] and rows[-1]['finished']
    resumed = SeatDriver(client, _StubBridge([]), 'g', record_dir=tmp_path)
    assert resumed.stats['ambiguous_writes'] == 1 and resumed._settle_until == 0


def test_a_replacement_driver_resumes_the_games_confirmed_writes(tmp_path):
    # Codex HOLD @a2fbb1a: after a daemon restart the earlier driver's committed bank trade is in the
    # server log; the new driver takes it over from submits.jsonl instead of counting it as a server move.
    client = _LossyLadder(commit=False)
    client.log.append({'bot_id': 'bot-red', 'action': dict(BANK['action'], player='red'), 'success': True})
    first = SeatDriver(client, _StubBridge([]), 'g', record_dir=tmp_path)
    first.bot_id = 'bot-red'
    first._record('submits.jsonl', {'action': BANK['action'], 'success': True, 'error': None, 'ambiguous': False})
    resumed = SeatDriver(client, _StubBridge([]), 'g', record_dir=tmp_path)
    resumed.bot_id = 'bot-red'
    assert resumed.landed == [BANK['action']] and resumed.stats['resumed_writes'] == 1
    assert resumed.audit()['timeouts'] == 0 and resumed.audit()['log_verified'] is True
    # Without the record the same entry is a move the driver did not make: counted, not credited.
    fresh = SeatDriver(client, _StubBridge([]), 'g')
    fresh.bot_id = 'bot-red'
    assert fresh.audit()['timeouts'] == 1


def _healthy(driver):
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_daemon
    return openhex_daemon._summary(dict(driver.stats, **driver.audit(), end_reason='completed'))['healthy']


def test_a_restart_keeps_a_recorded_refusal(tmp_path):
    # Codex HOLD @2e6ad60: a refusal recorded before the restart must still fail the health bar.
    class Refusing(_LossyLadder):
        def submit_action(self, game_id, action, duration_ms=None):
            self.submitted.append(action)
            self.log.append({'bot_id': 'bot-red', 'action': action, 'success': False})
            return {'success': False, 'error': 'Not enough resources', 'events': []}
    client = Refusing(commit=False)
    first = SeatDriver(client, _StubBridge([]), 'g', record_dir=tmp_path)
    first.bot_id = 'bot-red'
    first.submit(BANK['action'])
    resumed = SeatDriver(client, _StubBridge([]), 'g', record_dir=tmp_path)
    resumed.bot_id = 'bot-red'
    assert resumed.stats['rejected'] == 1 and resumed.audit()['server_refused'] == 1
    assert _healthy(resumed) is False
    # The server's own refusal count gates health even with no local record of it.
    fresh = SeatDriver(client, _StubBridge([]), 'g')
    fresh.bot_id = 'bot-red'
    assert fresh.stats['rejected'] == 0 and _healthy(fresh) is False


@pytest.mark.parametrize('interrupted', ['in_flight', 'while_settling'])
def test_an_interrupted_lost_write_survives_the_restart(tmp_path, interrupted):
    # Codex HOLD @2e6ad60: the pending marker precedes the POST and the ambiguous result precedes the wait.
    class Dying(_LossyLadder):
        def submit_action(self, game_id, action, duration_ms=None):
            if interrupted == 'in_flight':
                raise KeyboardInterrupt
            return super().submit_action(game_id, action, duration_ms)

        def sleep(self, seconds):
            raise KeyboardInterrupt
    first = SeatDriver(Dying(commit=True), _StubBridge([BANK]), 'g', record_dir=tmp_path)
    with pytest.raises(KeyboardInterrupt):
        first.step()
    rows = [json.loads(x) for x in (tmp_path / 'submits.jsonl').read_text().splitlines()]
    assert rows[0]['pending'] and (len(rows) == 1 if interrupted == 'in_flight' else rows[1]['ambiguous'])
    class Watching(_LossyLadder):
        def submit_action(self, game_id, action, duration_ms=None):
            self.sleeps_before_submit = self.sleeps
            self.submitted.append(action)
            return {'success': True, 'events': [], 'error': None}
    client = Watching(commit=True)
    end = {'decision': 'actions', 'action': {'type': 'endTurn'}, 'engine_action': {'type': 'end_turn'}}
    resumed = SeatDriver(client, _StubBridge([end]), 'g', record_dir=tmp_path)
    resumed.settle_s = 3
    resumed._settle_until = min(resumed._settle_until, __import__('time').time() + 3)
    assert resumed.stats['ambiguous_writes'] == 1 and resumed.landed == []
    resumed.step()  # settles the unresolved write, then decides afresh from the new state
    assert client.sleeps_before_submit >= 2 and client.submitted == [end['action']]
    assert _healthy(resumed) is False


@pytest.mark.parametrize('row', ['pending', 'ambiguous'])
def test_a_resumed_write_waits_a_full_window_from_the_restart(tmp_path, monkeypatch, row):
    # Codex HOLD @c06c353: sent at 0 s, admitted by the server at 20 s (bound runs to 80 s), the client gave up
    # at 30 s, the replacement starts at 70 s. Counting from sent_at would resume at 65 s; it must wait to 135 s.
    from tools.openhex import client as oh_client
    clock = {'t': 0.0}
    monkeypatch.setattr(oh_client.time, 'time', lambda: clock['t'])
    rows = [{'pending': True, 'seq': 1, 'action': BANK['action'], 'sent_at': 0.0}]
    if row == 'ambiguous':
        rows.append({'seq': 1, 'action': BANK['action'], 'success': None, 'error': 'timeout', 'ambiguous': True})
    (tmp_path / 'submits.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    clock['t'] = 70.0

    class Clocked(_LossyLadder):
        def sleep(self, seconds):
            self.sleeps += 1
            clock['t'] += seconds

        def submit_action(self, game_id, action, duration_ms=None):
            self.first_submit_at = clock['t']
            self.submitted.append(action)
            return {'success': True, 'events': [], 'error': None}
    client = Clocked(commit=False)
    end = {'decision': 'actions', 'action': {'type': 'endTurn'}, 'engine_action': {'type': 'end_turn'}}
    resumed = SeatDriver(client, _StubBridge([end]), 'g', record_dir=tmp_path)
    resumed.step()
    assert client.first_submit_at >= 70.0 + oh_client.SERVER_SETTLE_S > 80.0


def test_removal_and_server_moves_are_recorded_not_reported_clean():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_daemon
    client = _LossyLadder(True)
    client.state['leftPlayers'] = ['red']
    client.log += [{'bot_id': 'bot-red', 'action': {'type': 'rollDice', 'player': 'red'}, 'success': True},
                   {'bot_id': 'bot-red', 'action': {'type': 'endTurn', 'player': 'red'}, 'success': True},
                   {'bot_id': 'bot-red', 'action': {'type': 'leaveGame', 'player': 'red'}, 'success': True},
                   {'bot_id': 'bot-blue', 'action': {'type': 'endTurn', 'player': 'blue'}, 'success': True}]
    stats = SeatDriver(client, _StubBridge([]), 'g').run()
    assert stats['end_reason'] == 'removed' and stats['removed'] is True and stats['timeouts'] == 2
    assert stats['rejected'] == 0 and openhex_daemon._summary(stats)['healthy'] is False
    # The same game with no server moves for us and a normal finish is the only healthy shape.
    clean = dict(stats, end_reason='completed', removed=False, timeouts=0, log_verified=True)
    assert openhex_daemon._summary(clean)['healthy'] is True
    assert openhex_daemon._summary(dict(clean, timeouts=None, log_verified=False))['healthy'] is False


# ------------------------------------------------------------- (e) policy-free end-to-end games
@needs_reference
def test_ten_full_games_through_the_bridge_with_zero_rejections(tmp_path):
    for seed in range(10):
        table, drivers = _table_game(500 + seed, record=tmp_path if seed == 0 else None)
        outcome = table.play()
        assert outcome['winner'] is not None
        assert sum(d.stats['rejected'] for d in drivers.values()) == 0
        assert sum(d.stats['fallbacks'] for d in drivers.values()) == 0
        assert sum(d.stats['defaults'] for d in drivers.values()) == 0
        assert sum(d.stats['offers'] for d in drivers.values()) > 0
        assert all(d.audit()['timeouts'] == 0 and d.audit()['log_verified'] for d in drivers.values())
    # The recorded seat replays offline to the same actions (daemon --replay).
    color_dir = next(p for p in tmp_path.iterdir() if p.is_dir())
    seed = 500 * 4 + _table_colors(500).index(color_dir.name.split('-')[-1])
    out = replay(color_dir, Bridge(factory=GreedyRandom, seed=seed))
    assert out['decisions'] > 20 and out['errors'] == [] and out['different'] == []


def _table_colors(seed):
    from tools.openhex.client import LocalTable
    return LocalTable(seed).colors


# -------------------------------------------------------------- served bot (local weights only)
def _served_available():
    try:
        import numpy  # noqa: F401
        from catan_ai.api import value_weights_status
        return value_weights_status('planner_pv2_tiles_va_t9')[0]
    except Exception:  # noqa: BLE001
        return False


@needs_reference
@pytest.mark.skipif(not _served_available(), reason='served T9 weights or numpy unavailable')
def test_served_bot_plays_a_full_game_with_zero_rejections():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_local
    receipt = openhex_local.play(1, 'planner_pv2_tiles_va_t9', 'random', 3)
    assert receipt['rejected_actions'] == 0 and receipt['truncated'] == 0 and receipt['bridge_errors'] == 0
