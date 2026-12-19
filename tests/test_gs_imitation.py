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


# ------------------------------------------------------------------------------------------------ multi-shard labels
def _fake_shard(np, path, game0, decisions, rng):
    """A tiny extract shard: each decision has 3-5 single-row plans with distinct first moves; labels alternate
    searched / menu_only (menu_only: the GS move is a teacher plan) and a player-trade row that must be dropped."""
    P = {k: [] for k in ('p_game', 'p_decision', 'p_plan', 'p_first_move', 'p_raw', 'p_road_bias', 'p_log_prior',
                         'p_final', 'p_chosen', 'p_teacher')}
    R = {k: [] for k in ('game', 'decision', 'plan', 'weight')}
    L = {k: [] for k in ('l_game', 'l_decision', 'l_first_move', 'l_reason', 'l_plan', 'l_kind')}
    for d in range(decisions):
        g = game0 + d // 3
        n = int(rng.integers(3, 6))
        teacher_last = d % 2 == 1
        for i in range(n):
            t = teacher_last and i == n - 1
            P['p_game'].append(g), P['p_decision'].append(d), P['p_plan'].append(i)
            P['p_first_move'].append(10 + 2 * i), P['p_raw'].append(float(rng.normal()))
            P['p_road_bias'].append(0.0), P['p_log_prior'].append(np.nan if t else float(-i))
            P['p_final'].append(0.0), P['p_chosen'].append(i == 0), P['p_teacher'].append(t)
            R['game'].append(g), R['decision'].append(d), R['plan'].append(i), R['weight'].append(1.0)
        reason = gi.REASONS.index('menu_only' if teacher_last else 'searched')
        fm = 10 + 2 * (n - 1) if teacher_last else 10 + 2 * int(rng.integers(0, n - 1))
        if d % 5 == 4:
            reason, fm = gi.REASONS.index('player_trade'), -1
        for k, v in zip(L, (g, d, fm, reason, -1, 0)):
            L[k].append(v)
    arrays = {k: np.asarray(v) for k, v in {**P, **R, **L}.items()}
    arrays['p_decision'] = arrays['p_decision'].astype(np.int32)
    arrays['decision'] = arrays['decision'].astype(np.int32)
    arrays['plan'] = arrays['plan'].astype(np.int16)
    arrays['p_plan'] = arrays['p_plan'].astype(np.int16)
    arrays['p_first_move'] = arrays['p_first_move'].astype(np.int16)
    arrays['weight'] = arrays['weight'].astype(np.float32)
    arrays['feat'] = rng.normal(size=(len(arrays['game']), 4)).astype(np.float16)
    np.savez(path, **arrays)


def test_load_data_labels_point_at_their_own_decision_across_shards(tmp_path):
    """Codex HOLD @f9ec9f2: shard-local GS groups were concatenated without offsets."""
    np = pytest.importorskip('numpy')
    rng = np.random.default_rng(3)
    _fake_shard(np, tmp_path / 'a.npz', 1000, 20, rng)
    _fake_shard(np, tmp_path / 'b.npz', 2000, 17, rng)
    menus, feats, info = gi.load_data(tmp_path, ['a', 'b'])
    assert len(menus) > 25 and len(feats)
    assert np.array_equal(menus.group_decision[info['gs_group']], np.arange(len(menus)))
    assert (menus.group_target[info['gs_group']] == 1).all()   # the hard target sits on GS's group
    searched = np.flatnonzero(info['gs_reason'] == gi.REASONS.index('searched'))
    sub = menus.subset(searched)
    local = info['gs_group'][searched] - menus.group_start[searched] + sub.group_start
    assert len(searched) and np.array_equal(sub.group_decision[local], np.arange(len(sub)))
    # the same decisions loaded shard by shard carry the same targets
    one = gi.load_data(tmp_path, ['b'])[0]
    assert np.array_equal(one.group_target, menus.group_target[-len(one.group_target):])


def test_read_prefix_refuses_a_sidecar_that_differs_from_its_seal(tmp_path):
    np = pytest.importorskip('numpy')
    import gzip
    import hashlib
    (tmp_path / 'search').mkdir()
    npz, side = tmp_path / 'search' / 'test-0000.npz', tmp_path / 'search' / 'test-0000.jsonl.gz'
    np.savez(npz, x=np.zeros((1, 2), np.float16))
    with gzip.open(side, 'wt') as f:
        f.write('{"game": 1}\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    done = {'shard_files_sha256': {'test-0000': {'search.npz': sha(npz), 'search.jsonl.gz': '0' * 64}}}
    (tmp_path / 'DONE.json').write_text(json.dumps(done))
    with pytest.raises(ValueError, match='jsonl.gz differs from the sealed sha256'):
        gi.read_prefix(tmp_path, 'test-0000', 1)
