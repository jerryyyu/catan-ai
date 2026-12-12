"""planner_pv2_tiles_va_p1 (P1 placement) and planner_pv2_tiles_va_t9_explore (T10 data) serving."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
np = pytest.importorskip('numpy')
from catan_ai import value_arms_serving as vas  # noqa: E402

WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))


def _python_engine():
    from catan_ai.engine import BACKEND
    return BACKEND == 'python'


def test_p1_pin_matches_its_meta():
    m = json.loads((ROOT / 'checkpoints' / 'value_tiles_va_p1.meta.json').read_text())
    assert m['pt_sha256'] == vas.PLACEMENT_ARMS['p1'] and m['value_arm'] == 'p1' and m['parity_max_abs_diff'] < 1e-4


def test_declarations_are_consistent():
    dev = json.loads((ROOT / 'experiments' / 'p1-dev.json').read_text())
    self_ = json.loads((ROOT / 'experiments' / 'p1-self-screen.json').read_text())
    assert self_['candidate'] == 'planner_pv2_tiles_va_p1' and self_['control'] == 'planner_pv2_tiles_va_t9'
    assert self_['panels'][0]['opponents'] == ['planner_pv2_tiles_va_t9'] * 3 and self_['panels'][0]['seed'] == 3400000
    js = {a: json.loads((ROOT / 'experiments' / f'jsettlers-p1-dev-{a}.json').read_text()) for a in ('t9', 'p1')}
    assert js['t9']['shards'] == js['p1']['shards'] == 4 and js['t9']['jsettlers']['seed'] == js['p1']['jsettlers']['seed'] == 20261121
    assert js['t9']['server']['port'] != js['p1']['server']['port']
    t10 = json.loads((ROOT / 'experiments' / 'value-data-t10.json').read_text())
    assert t10['policy'] == 'planner_pv2_tiles_va_t9_explore' and t10['seeds'] == [3500000, 100000]
    assert t10['split'] == {'train': [3500000, 95000], 'test': [3595000, 5000]}
    t11 = json.loads((ROOT / 'experiments' / 'value-data-t11.json').read_text())
    assert t11['policy'] == t10['policy'] and t11['seeds'] == [4000000, 400000]
    assert t11['split'] == {'train': [4000000, 380000], 'test': [4380000, 20000]}
    assert t11['seeds'][0] >= t10['seeds'][0] + t10['seeds'][1]  # disjoint from T10
    assert {k: t11[k] for k in ('max_turns', 'decision_rate', 'candidates', 'playouts', 'value_points', 'schema')} == \
        {k: t10[k] for k in ('max_turns', 'decision_rate', 'candidates', 'playouts', 'value_points', 'schema')}
    assert 'self_served' in dev['tables'] and 'jsettlers' in dev['tables']


# Evaluation blocks declared on open branches that are not on main yet (Codex HOLD @11c0780, #86): sealed
# unified-readout DEV screens (PR #84 width + T9 strength, PR #85 archive checkpoint). Recheck every branch with
# scripts/check_seed_blocks.py LO HI --self <config> before launching a new block.
RESERVED_OFF_MAIN = [(3640000, 3640127), (3641000, 3641399), (3642000, 3642047)]


@pytest.mark.parametrize('name', ['value-data-t10.json', 'value-data-t11.json'])
def test_data_blocks_overlap_no_declared_evaluation_block(name):
    sys.path.insert(0, str(ROOT / 'scripts'))
    from check_seed_blocks import overlaps
    first, count = json.loads((ROOT / 'experiments' / name).read_text())['seeds']
    last = first + count - 1
    # the encoder-v2 re-encode of the same games (value-v2-t1x.json) declares the same seeds by construction
    _, hits = overlaps(first, last, tree=ROOT, own={name, name.replace('value-data-', 'value-v2-')})
    assert hits == []
    assert not [r for r in RESERVED_OFF_MAIN if r[0] <= last and r[1] >= first]


@pytest.mark.skipif(not WEIGHTS, reason='local weights absent')
def test_p1_places_by_the_net_and_differs_from_the_economic_choice():
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    differs = 0
    for seed in range(3300001, 3300006):
        game = Game.new(list('abcd'), seed)
        p1, t9 = make_policy('planner_pv2_tiles_va_p1', seed), make_policy('planner_pv2_tiles_va_t9', seed)
        view = Observation.for_policy(game, 0, p1)
        choice = p1.choose(view, 0)
        assert choice in view.legal_actions(0) and choice['type'] == 'build_settlement'
        differs += choice != t9.choose(Observation.for_policy(game, 0, t9), 0)
        assert p1.choose(view, 0) == choice  # deterministic
    assert differs >= 1  # top-1 agreement with the economic choice was .41 on the placement test


@pytest.mark.skipif(not WEIGHTS, reason='local weights absent')
def test_explore_ends_the_turn_at_the_declared_rate_and_replays(monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation

    def play(rate, seed=4343):
        monkeypatch.setattr(vas, 'EXPLORE_END_TURN_RATE', rate)
        game = Game.new(list('abcd'), seed)
        bots = [make_policy('planner_pv2_tiles_va_t9_explore', seed * 17 + i + 1) for i in range(4)]
        trace, eligible = [], 0
        while game.winner is None and game.turn < 300:
            s = game.current
            view = Observation.for_policy(game, s, bots[s])
            legal = view.legal_actions(s)
            if view.phase == 'actions' and any(a['type'] == 'end_turn' for a in legal) \
                    and any(a['type'] in vas.ExploreEndTurnPlanner.BUILDS for a in legal):
                eligible += 1
            a = bots[s].choose(view, s)
            trace.append((s, a['type']))
            game.apply(s, a)
        return trace, eligible, sum(b.explored for b in bots)

    t_off, _, ex_off = play(0.0)
    assert ex_off == 0
    t_all, eligible, ex_all = play(1.0)
    assert eligible > 0 and ex_all == eligible  # every eligible decision explored
    assert play(1.0)[0] == t_all and play(0.05)[0] == play(0.05)[0]  # seeded: a replay reproduces the game


def _to_setup_index(seed, index, policy='planner_pv2_tiles_va_t9'):
    """The real game just before setup decision ``index`` (served bots), as scripts/setup_data._to_decision."""
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(list('abcd'), seed)
    bots = [make_policy(policy, seed * 17 + i + 1) for i in range(4)]
    k = 0
    while True:
        s = game.current
        if game.phase == 'setup_settlement':
            if k == index:
                return game, bots, s
            k += 1
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))


@pytest.mark.parametrize('index', [0, 4, 7])
def test_projected_setup_afterstates_match_the_engine(index):
    """Codex HOLD @3da1ce2: a second settlement's starting hand must be in the projected afterstate too."""
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from copy import deepcopy
    from catan_ai.encoding import encode
    from catan_ai.observation import Observation
    import setup_data
    game, bots, seat = _to_setup_index(42, index, policy='planner_offer_accept')  # no value weights needed
    bot = bots[seat]
    view = Observation.for_policy(game, seat, bot)
    assert view.setup_index == index
    legal, rows = vas.setup_afterstates(bot, view, seat)  # the planner's own row builder
    assert legal == view.legal_actions(seat)
    naive_differs = 0
    for action, projected in zip(legal, rows):
        after = deepcopy(game)
        after.apply(seat, action)
        actual = setup_data._encode_seat(after, seat, bot)
        assert [round(v, 6) for v in projected] == [round(v, 6) for v in actual], (index, action)
        naive = deepcopy(bot._world(view), {})  # the projection without the setup counters (the HOLD's bug)
        naive.apply(seat, action)
        naive_differs += encode(Observation.from_game(naive, seat, include_events=False), naive) != actual
        if index >= 4:
            assert sum(after.players[seat].resources.values()) > 0
    assert (naive_differs > 0) == (index >= 4)  # second placements lose their starting hand without the fix


# --- Serving: planner_pv2_tiles_va_p1 was the served default from 2026-12-10 (owner promotion, Jerry) until P1+E+T
# (tests/test_serve_p1_et.py) the same day, then P1+E+T+t12s (2026-12-11); it is now the second fallback and needs
# the same T9 + P1 weights.
# Chain: P1+E+T+t12s -> P1+E+T -> P1 -> planner_pv2_tiles_va_t9 -> planner_pv2_tiles -> planner_offer_accept -> Tactical, each with its reason.
# The synthetic exports (tests/test_serve_tiles.write_synthetic_tiles) carry the real layout and the gate-scored pins.

P1_REASON = 'P1 placement weights missing or unverified'
T9_REASON = 'T9 value weights missing or unverified'
TILES_REASON = 'Tiles value weights missing or unverified'
UNBOUND_REASON = 'Trained planner checkpoint is not bound to this server version'
SERVED = 'planner_pv2_tiles_va_p1_oh_et_t12s'  # the served P1+E+T+t12s (tests/test_serve_p1et_t12s.py); P1's links below are unchanged
P1ET = 'planner_pv2_tiles_va_p1_oh_et'  # the previous default, first fallback (tests/test_serve_p1_et.py)
P1 = 'planner_pv2_tiles_va_p1'


@pytest.fixture
def served_tmp(tmp_path, monkeypatch):
    """Every value stem in a temporary directory, with synthetic tiles, T9, P1 and t12s exports; returns their
    stems/shas."""
    from catan_ai import api, tiles_value
    from test_serve_tiles import REAL_P1_STEM, REAL_T9_STEM, REAL_T12S_STEM, write_synthetic_tiles
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'records'))
    ck = tmp_path / 'ck'
    ck.mkdir()
    monkeypatch.setattr(vas, 'CHECKPOINTS', ck)
    stems = {'tiles': tmp_path / 'value_tiles_synthetic', 't9': ck / 'value_tiles_va_t9', 'p1': ck / 'value_tiles_va_p1',
             't12s': ck / 'value_tiles_va_t12s'}
    monkeypatch.setattr(tiles_value, 'TILES_V1', stems['tiles'])
    shas = {'tiles': write_synthetic_tiles(stems['tiles']),
            't9': write_synthetic_tiles(stems['t9'], seed=7, meta_from=REAL_T9_STEM),
            'p1': write_synthetic_tiles(stems['p1'], seed=11, meta_from=REAL_P1_STEM),
            't12s': write_synthetic_tiles(stems['t12s'], seed=13, meta_from=REAL_T12S_STEM)}
    for arm in ('t9', 'p1', 't12s'):  # the synthetic exports stand in for the released ones
        monkeypatch.setitem(vas.RELEASE_NPZ, arm, shas[arm])
    api._value_weights_cache.clear()
    api.sessions.clear()
    yield stems, shas
    api._value_weights_cache.clear()
    api.sessions.clear()


def _client():
    from fastapi.testclient import TestClient
    from catan_ai.api import app
    return TestClient(app)


def _corrupt(stem):
    raw = bytearray(Path(f'{stem}.npz').read_bytes())
    raw[-1] ^= 1
    Path(f'{stem}.npz').write_bytes(bytes(raw))


def test_p1_is_the_first_fallback_of_the_served_default():
    from catan_ai import api
    assert api.T12S_POLICY == SERVED and api.TUNED_FALLBACK_POLICY == P1
    assert api.PLACEMENT_FALLBACK_POLICY == 'planner_pv2_tiles_va_t9'
    assert {SERVED, P1ET, P1} <= set(api.CHECKPOINT_POLICIES) and {SERVED, P1ET, P1} <= set(api.VALUE_WEIGHT_POLICIES)
    assert api.PLACEMENT_WEIGHT_POLICIES == (P1, P1ET, SERVED, *api.hybrid_serving.RELEASES) and api.P1_WEIGHTS_UNAVAILABLE == P1_REASON


def test_p1_served_when_t9_and_p1_weights_verify(served_tmp):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai import api
    _, shas = served_tmp
    client = _client()
    assert client.get('/api/bots').json() == {
        'default': SERVED, 'served': 'planner_hybrid_158k', 'served_available': False, 'fallback_reason': api.BOTH_UNAVAILABLE,
        'fallback_detail': 'planner_hybrid_158k unavailable (FileNotFoundError), planner_hybrid_205 unavailable (FileNotFoundError)', 'checkpoint_available': True, 'p1et_available': True, 'p1_available': True,
        't9_available': True, 'tiles_available': True}
    created = client.post('/api/games', json={'seed': 4})
    assert created.status_code == 200 and created.json()['opponent'] == SERVED
    session = api.sessions[created.json()['game_id']]
    assert all(isinstance(bot, vas.PlacementValuePlanner) for bot in session.bots.values())
    assert session.metadata['value_sha256'] == shas['t12s'] and session.metadata['placement_sha256'] == shas['p1']
    p1 = client.post('/api/games', json={'seed': 4, 'opponent': P1}).json()
    assert p1['opponent'] == P1
    assert all(type(bot) is vas.PlacementValuePlanner for bot in api.sessions[p1['game_id']].bots.values())
    for name in ('planner_pv2_tiles_va_t9', 'planner_pv2_tiles'):  # the fallbacks stay selectable by name
        assert client.post('/api/games', json={'seed': 4, 'opponent': name}).json()['opponent'] == name


def test_each_fallback_has_its_visible_reason(served_tmp, tmp_path, monkeypatch):
    """Remove one link at a time: P1 weights, T9 weights, tiles weights, then the checkpoint binding."""
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai import api
    from catan_ai.pv_search import PVSearchTilesPlanner
    from catan_ai.tactical import TacticalBot
    from catan_ai.unified_planner import AcceptanceOfferPlanner
    stems, _ = served_tmp
    client = _client()
    steps = [
        ('p1', 'planner_pv2_tiles_va_t9', P1_REASON, lambda b: isinstance(b, vas.ValueArmPlanner) and b.ARM == 't9'),
        ('t9', 'planner_pv2_tiles', T9_REASON, lambda b: type(b) is PVSearchTilesPlanner),
        ('tiles', 'planner_offer_accept', TILES_REASON, lambda b: type(b) is AcceptanceOfferPlanner),
        (None, 'tactical', UNBOUND_REASON, lambda b: isinstance(b, TacticalBot)),
    ]
    assert client.get('/api/bots').json()['default'] == SERVED
    for removed, default, reason, is_expected in steps:
        if removed:
            Path(f'{stems[removed]}.npz').unlink()
        else:
            monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(tmp_path / 'missing.json'))
        info = client.get('/api/bots').json()
        assert (info['default'], info['served'], info['served_available'], info['fallback_reason']) == \
            (default, api.SERVED_POLICY, False, reason)
        assert info['fallback_detail'] and str(tmp_path) not in info['fallback_detail']
        created = client.post('/api/games', json={'seed': 4}).json()
        assert created['opponent'] == default
        bots = api.sessions[created['game_id']].bots.values()
        assert all(is_expected(bot) for bot in bots) and not any(hasattr(bot, 'setup_net') for bot in bots)
        assert client.post('/api/games', json={'seed': 4, 'opponent': SERVED}).status_code == 503


@pytest.mark.parametrize('break_p1, detail', [
    ('corrupt', 'ValueError: tiles value weights do not match their metadata'),
    ('other_export', 'ValueError: P1 placement weights were not exported from the gate-scored checkpoint'),
])
def test_unverified_p1_weights_fall_back_to_t9(served_tmp, break_p1, detail):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from test_serve_tiles import REAL_T9_STEM, write_synthetic_tiles
    stems, _ = served_tmp
    if break_p1 == 'corrupt':
        _corrupt(stems['p1'])
    else:  # a self-consistent export of another .pt (T9's metadata) is not P1
        write_synthetic_tiles(stems['p1'], seed=11, meta_from=REAL_T9_STEM)
    info = _client().get('/api/bots').json()
    assert (info['default'], info['fallback_reason'], info['fallback_detail']) == \
        ('planner_pv2_tiles_va_t9', P1_REASON, detail)
    assert info['t9_available'] is True


def test_p1_weights_without_t9_do_not_serve_p1(served_tmp):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    stems, _ = served_tmp
    Path(f'{stems["t9"]}.npz').unlink()
    info = _client().get('/api/bots').json()
    assert (info['default'], info['fallback_reason'], info['t9_available']) == ('planner_pv2_tiles', T9_REASON, False)


def test_p1_weights_verified_once_per_file_version(served_tmp, monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai import tiles_value
    calls = []
    real = tiles_value.TilesValueNet

    def counting(stem):
        calls.append(Path(stem).name)
        return real(stem)
    monkeypatch.setattr(tiles_value, 'TilesValueNet', counting)
    client = _client()
    for _ in range(3):
        assert client.get('/api/bots').json()['default'] == SERVED
    assert calls.count('value_tiles_va_p1') == 1


def test_restart_recovery_checks_the_p1_weights(served_tmp):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai import api
    from test_serve_tiles import REAL_P1_STEM, write_synthetic_tiles
    stems, shas = served_tmp
    client = _client()
    created = client.post('/api/games', json={'seed': 4}).json()
    game_id = created['game_id']
    assert created['opponent'] == SERVED and api.pilot_store.load(game_id)['placement_sha256'] == shas['p1']
    api.sessions.clear()
    assert client.get(f'/api/games/{game_id}').status_code == 200
    api.sessions.clear()
    write_synthetic_tiles(stems['p1'], seed=12, meta_from=REAL_P1_STEM)  # different, self-consistent P1 weights
    api._value_weights_cache.clear()
    assert client.get(f'/api/games/{game_id}').status_code == 409


@pytest.mark.skipif(not WEIGHTS, reason='local weights absent')
def test_real_local_p1_weights_are_served(tmp_path, monkeypatch):
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai import api
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'records'))
    metas = {a: json.loads((ROOT / 'checkpoints' / f'value_tiles_va_{a}.meta.json').read_text())
             for a in ('t9', 'p1', 't12s')}
    # the served P1+E+T+t12s also needs the local t12s export; without it P1+E+T (same T9 + P1 weights) is the default
    t12s = (ROOT / 'checkpoints' / 'value_tiles_va_t12s.npz').exists()
    default, value = (SERVED, metas['t12s']['npz_sha256']) if t12s else (P1ET, metas['t9']['npz_sha256'])
    assert metas['p1']['npz_sha256'] == '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655'
    assert metas['t9']['npz_sha256'] == 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5'
    api._value_weights_cache.clear()
    api.sessions.clear()
    try:
        client = _client()
        info = client.get('/api/bots').json()
        assert info['default'] == default and info['served_available'] is False and info['t9_available'] is True
        assert info['p1_available'] is True and info['p1et_available'] is True
        created = client.post('/api/games', json={'seed': 4}).json()
        assert created['opponent'] == default
        meta = api.sessions[created['game_id']].metadata
        assert (meta['value_sha256'], meta['placement_sha256']) == (value, metas['p1']['npz_sha256'])
    finally:
        api.sessions.clear()
        api._value_weights_cache.clear()


RELEASED = {'t9': 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5',
            'p1': '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655',
            't12s': 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e'}


def test_release_pins_are_the_approved_exports():
    assert vas.RELEASE_NPZ == RELEASED
    for arm, sha in RELEASED.items():
        assert json.loads((ROOT / 'checkpoints' / f'value_tiles_va_{arm}.meta.json').read_text())['npz_sha256'] == sha


@pytest.mark.parametrize('arm, default, reason', [
    ('p1', 'planner_pv2_tiles_va_t9', P1_REASON),
    ('t9', 'planner_pv2_tiles', T9_REASON),
])
def test_self_consistent_export_with_another_digest_is_refused(served_tmp, monkeypatch, tmp_path, arm, default, reason):
    """Codex HOLD on PR #110 @6ebc4f5: an export whose own metadata is consistent and carries the arm's .pt label, but
    whose npz is not the released one, must neither be served by default nor be selectable by name."""
    if not _python_engine():
        pytest.skip('the served binding is for the pure-Python engine')
    from catan_ai import api
    stems, shas = served_tmp
    monkeypatch.setitem(vas.RELEASE_NPZ, arm, RELEASED[arm])  # the real pin; the synthetic export is not it
    meta = json.loads(Path(f'{stems[arm]}.meta.json').read_text())
    assert meta['npz_sha256'] == shas[arm] != RELEASED[arm] and meta['value_arm'] == arm
    client = _client()
    info = client.get('/api/bots').json()
    assert (info['default'], info['served_available'], info['fallback_reason']) == (default, False, reason)
    assert info['fallback_detail'] == f'ValueError: value_tiles_va_{arm}: npz {shas[arm]} is not the released export {RELEASED[arm]}'
    created = client.post('/api/games', json={'seed': 4}).json()
    assert created['opponent'] == default
    assert all(not hasattr(bot, 'setup_net') for bot in api.sessions[created['game_id']].bots.values())
    records = tmp_path / 'records'
    count = len(list(records.glob('*.json')))
    named = [SERVED, P1ET, P1] + (['planner_pv2_tiles_va_t9'] if arm == 't9' else [])
    for name in named:
        assert client.post('/api/games', json={'seed': 4, 'opponent': name}).status_code == 503
    assert len(list(records.glob('*.json'))) == count
    with pytest.raises(ValueError, match='is not the released export'):
        from catan_ai.bots import make_policy
        make_policy(SERVED, 1)
    with pytest.raises(ValueError, match='is not the released export'):
        make_policy(P1, 1)


@pytest.fixture(autouse=True)
def without_joint_exports(tmp_path, monkeypatch):
    # Exercise the legacy fallback chain even on a host with release 13 installed.
    from catan_ai import hybrid_serving
    monkeypatch.setattr(hybrid_serving, 'CHECKPOINTS', tmp_path / 'no-joint')
