"""GoodSettler-imitation extraction (scripts/gs_imitation.py): label matching, determinism and the hidden-information
boundary (the planner deciding from a GS chair sees GS's own hand only). The game tests play one short arena game
with ``ours:heuristic`` seats labelled as GoodSettler and skip when the reference engine, the v3 record seat's
weights or the native kernels are absent."""
import copy
import json
import os
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    sys.path.insert(0, str(p))

import gs_imitation as gi  # noqa: E402


# ------------------------------------------------------------------------------------------------ pure helpers
def test_canonical_orders_road_endpoints_and_merges_free_roads():
    a = {'type': 'buildRoad', 'vertices': [{'x': 2, 'y': -2, 'z': 1}, {'x': 2, 'y': -1, 'z': 1}]}
    b = {'type': 'placeFreeRoad', 'vertices': [{'x': 2, 'y': -1, 'z': 1}, {'x': 2, 'y': -2, 'z': 1}]}
    c = {'type': 'buildRoad', 'edge': [{'x': 2, 'y': -1, 'z': 1}, {'x': 2, 'y': -2, 'z': 1}]}
    assert gi.canonical(a) == gi.canonical(b) == gi.canonical(c)
    assert gi.canonical({'type': 'playKnight', 'location': {'x': 0, 'y': 0, 'z': 0}}) == 'playKnight'
    assert gi.canonical({'type': 'playYearOfPlenty', 'resources': ['ore', 'brick']}) == \
        gi.canonical({'type': 'playYearOfPlenty', 'resources': ['brick', 'ore']})
    assert gi.canonical({'type': 'tradeWithBank', 'offering': {'wheat': 4}, 'requesting': {'ore': 1}}) != \
        gi.canonical({'type': 'tradeWithBank', 'offering': {'wheat': 4}, 'requesting': {'wood': 1}})


def test_turn_rest_stops_at_end_turn_and_flags_player_trades():
    log = [{'color': 'red', 'success': True, 'action': {'type': 'buildRoad', 'vertices': []}},
           {'color': 'blue', 'success': True, 'action': {'type': 'rejectTrade', 'tradeId': 1}},
           {'color': 'red', 'success': False, 'action': {'type': 'buildCity', 'vertex': {}}},
           {'color': 'red', 'success': True, 'action': {'type': 'proposeTrade'}},
           {'color': 'red', 'success': True, 'action': {'type': 'playKnight'}},
           {'color': 'red', 'success': True, 'action': {'type': 'moveRobber'}},
           {'color': 'red', 'success': True, 'action': {'type': 'endTurn'}},
           {'color': 'red', 'success': True, 'action': {'type': 'buyDevCard'}}]
    rest, traded = gi.turn_rest(log, 0, 'red')
    assert [a['type'] for a in rest] == ['buildRoad', 'playKnight'] and traded


def test_label_reasons_and_plan_match():
    key = lambda a: gi.canonical({'type': {'buy_development': 'buyDevCard', 'end_turn': 'endTurn'}[a['type']]})  # noqa: E731
    rec = {'plans': [{'plan': [], 'first_move': 0}, {'plan': [{'type': 'buy_development'}], 'first_move': 1}],
           'teacher': None}
    got = gi.label(rec, {'type': 'buyDevCard'}, [{'type': 'buyDevCard'}], False, key)
    assert (got['gs_reason'], got['gs_first_move'], got['gs_plan'], got['gs_kind']) == ('searched', 1, 1, 'dev_buy')
    got = gi.label(rec, {'type': 'buyDevCard'}, [{'type': 'buyDevCard'}, {'type': 'buyDevCard'}], False, key)
    assert got['gs_reason'] == 'searched' and got['gs_plan'] == -1
    assert gi.label(rec, {'type': 'proposeTrade'}, [], True, key)['gs_reason'] == 'player_trade'
    assert gi.label(rec, {'type': 'buildCity', 'vertex': {'x': 0, 'y': 0, 'z': 0}}, [], False, key)['gs_reason'] == \
        'not_in_menu'
    rec['teacher'] = {'plans': [{'plan': [{'type': 'end_turn'}], 'first_move': 0}]}
    rec['plans'] = rec['plans'][1:]
    assert gi.label(rec, {'type': 'endTurn'}, [], False, key)['gs_reason'] == 'menu_only'


# ------------------------------------------------------------------------------------------------ one game
def _ready():
    from tools.openhex.client import REFERENCE
    if not (REFERENCE / 'openhex' / 'engine.py').exists():
        return 'runs/external/openhex absent (scripts/openhex_build.py)'
    if not (ROOT / 'checkpoints' / 'value-t16v3.npz').exists():
        return 'checkpoints/value-t16v3.npz absent (local weights)'
    if os.environ.get('CATAN_ARENA_TILES_DTYPE') != 'float32':
        return 'the v3 record seat needs CATAN_ARENA_TILES_DTYPE=float32 and CATAN_TILES_ACCEL=1'
    return None


@pytest.fixture(scope='module')
def replay():
    why = _ready()
    if why:
        pytest.skip(why)
    from tools.openhex import client
    from tools.openhex.arena import play_game
    from arena_value_rows import replay_from_table
    init = client.LocalTable.__init__

    def with_events(self, *a, **kw):
        init(self, *a, **kw)
        self._events = []
    client.LocalTable.__init__ = with_events
    dtype = os.environ.pop('CATAN_ARENA_TILES_DTYPE')   # the heuristic seats are not tiles seats
    try:
        labels = ['gs', 'gs', 'ours', 'gs']
        for seed in range(9100, 9110):
            got = {}
            play_game(seed, 0, ['ours:heuristic'] * 4, 3000,
                      capture_replay=lambda t, s=seed, g=got: g.update(r=replay_from_table(t, s, labels)))
            if 'r' in got:
                return json.loads(json.dumps(got['r'], default=str))
    finally:
        client.LocalTable.__init__ = init
        os.environ['CATAN_ARENA_TILES_DTYPE'] = dtype
    pytest.skip('no finished heuristic game in the seed range')


def _digest(out):
    import hashlib
    h = hashlib.sha256()
    for rec in out['records']:
        h.update(json.dumps(rec, sort_keys=True).encode())
    for k in sorted(out['payload']):
        v = out['payload'][k]
        h.update(k.encode())
        h.update(b'\n'.join(v) if k == 'lines' else v.tobytes())
    return h.hexdigest()


def test_extraction_is_deterministic_and_labels_gs_seats_only(replay):
    ex = gi.Extractor(None)
    a, b = ex.game(copy.deepcopy(replay)), ex.game(copy.deepcopy(replay))
    assert a['counts']['recorded'] > 0
    assert _digest(a) == _digest(b)
    gs = set(gi.gs_colors(replay))
    assert {r['gs_color'] for r in a['records'] if 'gs_color' in r} <= gs and len(gs) == 3
    assert sum(a['counts'][r] for r in gi.REASONS) == a['counts']['recorded']


def test_other_seats_hidden_hands_never_reach_the_records(replay):
    """Scramble every other seat's resource types and development cards (same counts) at each GS decision: the
    records and afterstate rows must not change."""
    from tools.openhex.client import reference
    oh = reference()
    rng = random.Random(5)
    changed = []

    def scramble(table, color):
        saved = [(p, dict(p.hand), dict(p.dev_cards)) for p in table.state.players if p.color.value != color]
        for p, hand, dev in saved:
            n = sum(hand.values())
            new = dict.fromkeys(oh.Resource, 0)
            for _ in range(n):
                new[rng.choice(list(oh.Resource))] += 1
            changed.append({r: n for r, n in new.items() if n} != {r: n for r, n in hand.items() if n})
            p.hand.clear()
            p.hand.update(new)
            m = sum(dev.values())
            cards = list(oh.DevCard)
            nd = dict.fromkeys(cards, 0)
            for _ in range(m):
                nd[rng.choice(cards)] += 1
            p.dev_cards.clear()
            p.dev_cards.update(nd)

        def restore():
            for p, hand, dev in saved:
                p.hand.clear()
                p.hand.update(hand)
                p.dev_cards.clear()
                p.dev_cards.update(dev)
        return restore

    ex = gi.Extractor(None)
    plain = ex.game(copy.deepcopy(replay))
    scrambled = ex.game(copy.deepcopy(replay), scramble=scramble)
    assert plain['counts']['recorded'] > 0 and sum(changed) > 10   # the scramble really moved hidden cards
    assert _digest(plain) == _digest(scrambled)
