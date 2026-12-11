"""OpenHex-tuned T9 (src/catan_ai/openhex_tuned.py): switch isolation, equality with T9 when every switch is
off, acceptance-weighted offers, expansion, the clone accept head and the hidden-information boundary.

Game tests need NumPy and the local T9 weights (``checkpoints/value_tiles_va_t9.npz``, never committed); the
accept-head tests also need the daddy-o clone (``runs/openhex-clone-v1/daddy-o/clone.npz``, local)."""
import json
import random
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import openhex_tuned as ot  # noqa: E402
from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_T9 = (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').exists()
HAVE_CLONE = Path(f'{ot.CLONE_STEM}.npz').exists()
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_T9), reason='needs numpy and the local T9 weights')
needs_clone = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_T9 and HAVE_CLONE), reason='needs the local daddy-o clone')
T9 = 'planner_pv2_tiles_va_t9'
B, L, W, G, O = Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE


def t9(seed):
    from catan_ai.bots import make_policy
    return make_policy(T9, seed)


def variant(switches, seed, **kw):
    return ot.make(switches, random.Random(seed), **kw)


def play(policies, seed, max_decisions=6000, twin=None, on_decision=None):
    """Seeded game; returns (game, [(seat, phase, action)]). ``twin`` is asked every seat-0 view too."""
    game = Game.new([f'p{s}' for s in range(4)], seed)
    trace = []
    while game.winner is None and len(trace) < max_decisions:
        seat = game.current
        view = Observation.for_policy(game, seat, policies[seat])
        if on_decision is not None:
            on_decision(game, seat, view)
        action = policies[seat].choose(view, seat)
        if twin is not None and seat == 0:
            twin.append((view.phase, action, twin_policy[0].choose(view, seat)))
        trace.append((seat, view.phase, json.dumps(action, sort_keys=True)))
        game.apply(seat, action)
    return game, trace


twin_policy = [None]


# ------------------------------------------------------------------------------------------------ pure helpers
def test_registry_names_and_switches():
    from catan_ai.bots import OPENHEX_TUNED
    assert OPENHEX_TUNED == {'planner_pv2_tiles_va_t9_oh': 'ETA', 'planner_pv2_tiles_va_t9_oh_e': 'E',
                             'planner_pv2_tiles_va_t9_oh_t': 'T', 'planner_pv2_tiles_va_t9_oh_a': 'A'}
    with pytest.raises(ValueError, match='unknown switches'):
        ot.make('X')


def test_acceptance_lookup_follows_the_declared_order():
    table = ot.load_acceptance()
    assert table['1:1']['by_get']['ore']['p'] == ot.acceptance(table, '1:1', Resource.ORE)
    assert ot.acceptance(table, '2:1', 'lumber') == table['2:1']['by_get']['lumber']['p']
    assert ot.acceptance(table, '9:9', Resource.ORE) == table['other']['p']
    cell = dict(table['1+1:1'], by_get={})
    assert ot.acceptance({'1+1:1': cell, 'other': table['other']}, '1+1:1', 'wool') == cell['p']
    # the fit: 2:1 and 1+1:1 execute far more often than 1:1 on the ladder
    assert table['2:1']['p'] > 2 * table['1:1']['p'] and table['1+1:1']['p'] > 2 * table['1:1']['p']


def test_acceptance_table_records_its_recipe():
    data = json.loads(ot.ACCEPTANCE_TABLE.read_text())
    assert data['recipe']['script'] == 'scripts/openhex_trade_acceptance.py'
    assert data['game_ids_sha256'] == json.loads((ROOT / 'experiments' / 'openhex-rows-v1.json').read_text())[
        'roots'][0]['game_ids_sha256']
    assert sum(v['offers'] for v in data['table'].values()) == data['offers']


def test_offer_shapes_and_gives():
    hand = {B: 2, L: 1, W: 0, G: 0, O: 0}
    shapes = sorted(ot.OpenHexTunedPlanner._shape(g) for g in ot.OpenHexTunedPlanner._gives(hand))
    assert shapes == ['1+1:1', '1:1', '1:1', '2:1']
    assert set(shapes) <= set(ot.OFFER_SHAPES)


def test_bank_completions_use_only_surplus_cards():
    view = SimpleNamespace(rates={r: 4 for r in Resource} | {O: 2})
    hand = {B: 1, L: 1, W: 0, G: 1, O: 3}
    out = ot.OpenHexTunedPlanner._completions(view, hand, [W])
    assert out == [[{'type': 'bank_trade', 'give': 'ore', 'receive': 'wool'}]]
    two = ot.OpenHexTunedPlanner._completions(view, {B: 1, L: 1, W: 0, G: 0, O: 4}, [W, G])
    assert two == [[{'type': 'bank_trade', 'give': 'ore', 'receive': 'wool'},
                    {'type': 'bank_trade', 'give': 'ore', 'receive': 'grain'}]]
    assert ot.OpenHexTunedPlanner._completions(view, {B: 1, L: 1, W: 0, G: 1, O: 1}, [W]) == []


def _board_game(seed=3):
    game = Game.new([f'p{s}' for s in range(4)], seed)
    for p in game.players:
        p.settlements, p.cities, p.roads = set(), set(), set()
    return game


def test_road_distances_count_roads_and_respect_blocks():
    game = _board_game()
    nb = game.board.neighbors
    v = 0
    n = nb[v][0]
    game.players[0].settlements = {v}
    game.players[0].roads = {tuple(sorted((v, n)))}
    d = ot.road_distances(game, 0)
    assert d[v] == 0 and d[n] == 0
    for m in nb[n]:
        if m != v:
            assert d[m] == 1
    # an opponent road on (n, m) closes that edge; an opponent building at m stops paths through it
    m = next(x for x in nb[n] if x != v)
    game.players[1].roads = {tuple(sorted((n, m)))}
    assert ot.road_distances(game, 0).get(m, 99) > 1
    game.players[1].roads = set()
    game.players[1].settlements = {m}
    d2 = ot.road_distances(game, 0)
    assert d2[m] == 1 and all(d2.get(k, 99) >= 2 for k in nb[m] if k not in (n,) and k not in d)


def test_race_value_prefers_spots_we_reach_first():
    game = _board_game()
    nb = game.board.neighbors
    v = 0
    n = nb[v][0]
    game.players[0].settlements = {v}
    game.players[0].roads = {tuple(sorted((v, n)))}
    alone = ot.race_value(game, 0)
    assert alone > 0
    # an opponent already touching every spot we could reach makes the race worse, never better
    reach = [k for k, dk in ot.road_distances(game, 0).items() if dk <= ot.MAX_DISTANCE]
    game.players[2].roads = {tuple(sorted((k, nb[k][0]))) for k in reach if nb[k][0] not in (v, n)}
    assert ot.race_value(game, 0) <= alone
    game.players[0].settlements = {v, *range(100, 104)}  # five settlements: no expansion left
    assert ot.race_value(game, 0) == 0.0


# ------------------------------------------------------------------------------------------------ games
@needs_model
@pytest.mark.parametrize('seed', [11, 12])
def test_all_switches_off_is_t9_action_for_action(seed):
    a = [t9(seed * 17 + s + 1) for s in range(4)]
    b = [variant('', seed * 17 + 1)] + [t9(seed * 17 + s + 1) for s in range(1, 4)]
    g1, t1 = play(a, seed)
    g2, t2 = play(b, seed)
    assert t1 == t2 and g1.winner == g2.winner
    assert b[0].stats == {k: 0 for k in b[0].stats} and b[0].clone_status == 'off'


DOMAIN = {
    'E': lambda phase, mine, theirs: phase == 'actions',
    'T': lambda phase, mine, theirs: phase == 'actions' and 'offer_trade' in (mine['type'], theirs['type']),
    'A': lambda phase, mine, theirs: phase == 'trade_response',
}


@needs_model
@pytest.mark.parametrize('switch', ['E', 'T', 'A'])
def test_each_switch_changes_only_its_own_decisions(switch):
    if switch == 'A' and not HAVE_CLONE:
        pytest.skip('needs the local daddy-o clone')
    changed = 0
    for seed in (21, 22):
        pairs = []
        twin_policy[0] = t9(seed * 17 + 1)
        pol = [variant(switch, seed * 17 + 1)] + [t9(seed * 17 + s + 1) for s in range(1, 4)]
        play(pol, seed, twin=pairs)
        for phase, mine, theirs in pairs:
            if mine != theirs:
                changed += 1
                assert DOMAIN[switch](phase, mine, theirs), (switch, phase, mine, theirs)
    assert changed > 0


@needs_model
def test_offer_gain_is_weighted_by_acceptance():
    seen = 0
    for seed in (31, 32, 33):
        policy = variant('T', seed)
        game = Game.new([f'p{s}' for s in range(4)], seed)
        others = [t9(seed * 17 + s) for s in range(4)]
        steps = 0
        while game.winner is None and steps < 1500 and seen < 6:
            seat = game.current
            view = Observation.for_policy(game, seat, others[seat])
            if seat == 0 and view.phase == 'actions':
                policy.acceptance_table = {s: {'p': 1.0, 'by_get': {}} for s in (*ot.OFFER_SHAPES, 'other')}
                raw = {json.dumps([o['give'], o['receive']], sort_keys=True): g
                       for g, o in policy.ranked_offers(view, seat)}
                policy.acceptance_table = ot.load_acceptance()
                weighted = policy.ranked_offers(view, seat)
                for g, o in weighted:
                    key = json.dumps([o['give'], o['receive']], sort_keys=True)
                    shape = ot.OpenHexTunedPlanner._shape({Resource(r): k for r, k in o['give'].items()})
                    p = ot.acceptance(policy.acceptance_table, shape, next(iter(o['receive'])))
                    assert g == pytest.approx(p * raw[key]) and g > ot.OH_OFFER_MARGIN
                    seen += 1
                # everything that pays after weighting also paid unweighted, and the order is by weighted gain
                assert [g for g, _ in weighted] == sorted((g for g, _ in weighted), reverse=True)
            game.apply(seat, others[seat].choose(view, seat))
            steps += 1
    assert seen > 0


@needs_model
def test_t_makes_at_most_three_distinct_offers_per_turn():
    policy = variant('T', 41)
    pol = [policy] + [t9(41 * 17 + s + 1) for s in range(1, 4)]
    _, trace = play(pol, 41)
    by_turn = {}
    game = Game.new([f'p{s}' for s in range(4)], 41)
    for seat, _phase, action in trace:
        a = json.loads(action)
        if seat == 0 and a['type'] == 'offer_trade':
            by_turn.setdefault(game.turn, []).append(json.dumps([a['give'], a['receive']], sort_keys=True))
        game.apply(seat, a)
    assert by_turn and policy.stats['oh_offers'] == sum(len(v) for v in by_turn.values())
    assert all(len(v) <= ot.OFFERS_PER_TURN and len(set(v)) == len(v) for v in by_turn.values())


def _position(seed, want):
    """A seat-0 actions-phase position from T9 self-play where ``want(game)`` holds, or None."""
    pol = [t9(seed * 17 + s + 1) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], seed)
    for _ in range(4000):
        if game.winner is not None:
            return None
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        if seat == 0 and view.phase == 'actions' and want(game):
            return game
        game.apply(seat, pol[seat].choose(view, seat))
    return None


@needs_model
def test_expansion_takes_an_affordable_legal_spot_when_the_margin_allows(monkeypatch):
    game = None
    for seed in range(51, 60):
        game = _position(seed, lambda g: bool(g._legal_settlements(0)))
        if game is not None:
            break
    assert game is not None
    game.players[0].resources = {B: 1, L: 1, W: 1, G: 1, O: 0}
    view = Observation.from_game(game, 0)
    assert any(a['type'] == 'build_settlement' for a in view.actions)
    policy = variant('E', 5)
    monkeypatch.setattr(ot, 'SETTLE_MARGIN', 1e9)
    action = policy.choose(view, 0)
    assert action['type'] == 'build_settlement' and policy.stats['settle_forced'] == 1
    # with no margin the settlement is played only when the value net itself rates it best
    monkeypatch.setattr(ot, 'SETTLE_MARGIN', -1e9)
    assert variant('E', 5)._expansion(view, 0) is None
    # missing one card with four spare ore at 4:1: the bank trade that completes the settlement comes first
    game.players[0].resources = {B: 1, L: 1, W: 0, G: 1, O: 4}
    view = Observation.from_game(game, 0)
    monkeypatch.setattr(ot, 'SETTLE_MARGIN', 1e9)
    policy = variant('E', 5)
    action = policy.choose(view, 0)
    assert view.rates[O] <= 4
    assert action == {'type': 'bank_trade', 'give': 'ore', 'receive': 'wool'}
    assert policy.stats['settle_bank_completed'] == 1


@needs_model
def test_pv_scoring_matches_the_served_pick():
    from catan_ai.pv_search import candidate_sequences
    checked = 0
    for seed in (61, 62):
        served = t9(seed)
        mine = variant('E', seed)
        game = Game.new([f'p{s}' for s in range(4)], seed)
        pol = [t9(seed * 17 + s + 1) for s in range(4)]
        for _ in range(1200):
            if game.winner is not None:
                break
            seat = game.current
            view = Observation.for_policy(game, seat, pol[seat])
            if view.phase == 'actions' and any(a['type'] == 'end_turn' for a in view.actions):
                served._served_tree = mine._served_tree = None
                pick = served._pick(view, seat)
                scored = mine._score_sequences(view, seat, candidate_sequences(mine, view, seat, mine.K))
                assert mine._argmax(scored)[0] == pick
                checked += 1
            game.apply(seat, pol[seat].choose(view, seat))
    assert checked > 20


# ------------------------------------------------------------------------------------------------ accept head
@needs_clone
def test_accept_head_loads_and_answers_legally():
    policy = variant('A', 71)
    assert policy.clone_status == 'loaded'
    answered = []

    def watch(game, seat, view):
        if seat == 0 and view.phase == 'trade_response':
            answered.append(view)
    for seed in (71, 72, 73):
        pol = [policy] + [t9(seed * 17 + s + 1) for s in range(1, 4)]
        play(pol, seed, on_decision=watch)
        if answered:
            break
    assert answered and policy.stats['accept_clone'] == len(answered)
    for view in answered[:10]:
        assert policy.choose(view, 0) in view.actions


@needs_clone
def test_accept_head_refuses_a_tampered_clone(tmp_path):
    stem = tmp_path / 'clone'
    shutil.copy(f'{ot.CLONE_STEM}.npz', f'{stem}.npz')
    shutil.copy(f'{ot.CLONE_STEM}.meta.json', f'{stem}.meta.json')
    assert variant('A', 1, clone_stem=stem).clone_status == 'loaded'
    raw = bytearray(Path(f'{stem}.npz').read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    Path(f'{stem}.npz').write_bytes(bytes(raw))
    meta = json.loads(Path(f'{stem}.meta.json').read_text())
    import hashlib
    meta['npz_sha256'] = hashlib.sha256(bytes(raw)).hexdigest()  # a consistent but foreign checkpoint
    Path(f'{stem}.meta.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='pinned daddy-o clone'):
        variant('A', 1, clone_stem=stem)


@needs_model
def test_accept_falls_back_to_t9_without_the_clone(tmp_path):
    policy = variant('A', 81, clone_stem=tmp_path / 'absent')
    assert policy.clone_status == 'missing'
    seed = 81
    pol = [policy] + [variant('T', seed * 17 + s + 1) for s in range(1, 4)]
    base = [t9(seed * 17 + 1)] + [variant('T', seed * 17 + s + 1) for s in range(1, 4)]
    _, t1 = play(pol, seed)
    _, t2 = play(base, seed)
    assert t1 == t2 and policy.stats['accept_fallback'] > 0


# ------------------------------------------------------------------------------------------------ boundary
def _scramble(game, seat, rng):
    """The same public position with the other seats' hidden cards redealt among them and the deck: each hand
    keeps its size and each resource its total (so the bank is unchanged); development cards keep their turns."""
    other = deepcopy(game)
    seats = [s for s in range(len(other.players)) if s != seat]
    pool = [r for s in seats for r, n in other.players[s].resources.items() for _ in range(n)]
    rng.shuffle(pool)
    for s in seats:
        n = sum(other.players[s].resources.values())
        hand = {r: 0 for r in Resource}
        for r in pool[:n]:
            hand[r] += 1
        pool = pool[n:]
        other.players[s].resources = hand
    cards = [c for s in seats for c, _ in other.players[s].development if c != 'victory_point'] + [
        c for c in other.deck if c != 'victory_point']
    rng.shuffle(cards)
    for s in seats:
        dev = []
        for card, turn in other.players[s].development:
            dev.append((card, turn) if card == 'victory_point' else (cards.pop(), turn))
        other.players[s].development = dev
    other.deck = [c if c == 'victory_point' else cards.pop() for c in other.deck]
    return other


@needs_model
def test_decisions_read_the_observation_only():
    """Redrawing opponents' hidden hands, cards and the deck changes no decision of the tuned planner."""
    rng = random.Random(5)
    checked = 0
    pol = [t9(91 * 17 + s + 1) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], 91)
    while game.winner is None and checked < 60:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        if view.phase in ('actions', 'trade_response', 'discard', 'robber', 'steal'):
            hidden = _scramble(game, seat, rng)
            v2 = Observation.for_policy(hidden, seat, pol[seat])
            switches = 'ETA' if HAVE_CLONE else 'ET'
            a = variant(switches, 7).choose(view, seat)
            b = variant(switches, 7).choose(v2, seat)
            assert a == b, (view.phase, a, b)
            checked += 1
        game.apply(seat, pol[seat].choose(view, seat))
    assert checked >= 30


# ------------------------------------------------------------------------------------------------ screen path
@needs_model
def test_screen_path_fails_closed_without_the_clone(tmp_path, monkeypatch):
    """Regression (Codex HOLD @36f6f2a): under the arena's strict flag an A arm never falls back to T9."""
    monkeypatch.setenv(ot.STRICT_ENV, '1')
    with pytest.raises(ValueError, match='no fallback'):
        variant('A', 1, clone_stem=tmp_path / 'absent')
    monkeypatch.delenv(ot.STRICT_ENV)
    fallback = variant('A', 1, clone_stem=tmp_path / 'absent')   # production keeps the T9 fallback ...
    assert fallback.clone_status == 'missing'
    with pytest.raises(ValueError, match='without the pinned clone'):
        fallback.admission_identity()                               # ... but never passes admission


def test_arena_and_policy_share_the_strict_flag():
    sys.path.insert(0, str(ROOT))
    from tools.openhex import arena
    assert ot.STRICT_ENV == arena.STRICT_ENV


@needs_clone
def test_admission_identity_names_the_pinned_clone_and_table(tmp_path):
    ident = variant('ETA', 1).admission_identity()
    assert ident['switches'] == 'ETA' and ident['clone_status'] == 'loaded'
    assert ident['clone_npz_sha256'] == ot.CLONE_NPZ_SHA256 and ident['clone_meta_sha256'] == ot.CLONE_META_SHA256
    assert ident['acceptance_table_sha256'] == __import__('hashlib').sha256(ot.ACCEPTANCE_TABLE.read_bytes()).hexdigest()
    assert variant('E', 1).admission_identity() == {'switches': 'E', 'clone_status': 'off'}
    # metadata tampered alone (weights intact) is refused by the meta pin
    stem = tmp_path / 'clone'
    shutil.copy(f'{ot.CLONE_STEM}.npz', f'{stem}.npz')
    meta = json.loads(Path(f'{ot.CLONE_STEM}.meta.json').read_text())
    meta['max_offers_per_turn'] = 9
    Path(f'{stem}.meta.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='clone metadata'):
        variant('A', 1, clone_stem=stem)


@needs_clone
def test_arena_admission_refuses_an_a_arm_without_its_clone(monkeypatch):
    sys.path.insert(0, str(ROOT))
    from tools.openhex import arena
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    monkeypatch.setenv(arena.ECONOMIC_ENV, '')
    monkeypatch.delenv(arena.ECONOMIC_ENV)
    config, _ = arena.load_config(ROOT / 'experiments' / 'openhex-tuned-dev.json')
    record = arena.admit(dict(config, status='ready'))
    oh = record['policies']['ours:planner_pv2_tiles_va_t9_oh']
    assert oh['clone_npz_sha256'] == ot.CLONE_NPZ_SHA256 and oh['value_npz_sha256']
    assert oh['model_hash'] == record['economic']['model_hash'] == record['policies'][
        'ours:planner_pv2_tiles_va_t9']['model_hash']
    assert record['artifacts']['daddy-o-clone']['npz_sha256'] == ot.CLONE_NPZ_SHA256
    monkeypatch.setattr(ot, 'CLONE_STEM', Path('/nonexistent/clone'))
    with pytest.raises(arena.AdmissionRefused, match='no fallback'):
        arena.admit(dict(config, status='ready', artifacts={}, matchups=[
            m for m in config['matchups'] if 'plugin' not in ''.join(m['opponents'])]))
