"""planner_pv2_tiles_va_p1_oh_et_t12s (P1+E+T with the released t12s value net) is the served default since 2026-12-11
(owner promotion, Jerry, on the OpenHex arena DEV experiments/openhex-p1et-t12-dev.json: +2.71 pp, LB +0.05 pp; the
predeclared +3 pp point bar was missed and there is no held-out confirmation; release row 12).

Chain: P1+E+T+t12s -> planner_pv2_tiles_va_p1_oh_et (t12s value weights missing or unverified) -> P1 (table) -> T9 ->
tiles -> offer_accept -> Tactical. The served bot is ``openhex_tuned.OpenHexTunedP1T12sPlanner``: the served P1+E+T
whose actions-phase net is ``value_tiles_va_t12s`` (``value_arms_serving.T12_ARMS`` + ``RELEASE_NPZ['t12s']``), the
same bytes as the arena's DEV candidate ``planner_pv2_tiles_p1et_t12dev`` with arm t12s, and the same decisions.
The links below P1+E+T are covered by tests/test_serve_p1_et.py, tests/test_p1_t10_serving.py and
tests/test_serve_tiles.py.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'tests'))
np = pytest.importorskip('numpy')
from catan_ai import openhex_tuned as ot  # noqa: E402
from catan_ai import value_arms_serving as vas  # noqa: E402
from catan_ai.engine import BACKEND, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
import test_p1_t10_serving as p1_serving  # noqa: E402

_client = p1_serving._client
served_tmp = p1_serving.served_tmp  # synthetic tiles, T9, P1 and t12s exports, released for the test

SERVED = 'planner_pv2_tiles_va_p1_oh_et_t12s'
P1ET = 'planner_pv2_tiles_va_p1_oh_et'
ARENA = 'planner_pv2_tiles_p1et_t12dev'
T12S_REASON = 't12s value weights missing or unverified'
# t12s: the .pt the T12 DEV self-screen pinned and its export (DEV stem value_tiles_dev_t12s, release value_tiles_va_t12s)
T12S_PT = '570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e'
T12S_NPZ = 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e'
RELEASED = {'t9': 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5',
            'p1': '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655', 't12s': T12S_NPZ}
CK = ROOT / 'checkpoints'
WEIGHTS = all((CK / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1', 't12s'))
DEV_EXPORT = (CK / 'value_tiles_dev_t12s.npz').exists()
python_only = pytest.mark.skipif(BACKEND != 'python', reason='the served binding is for the pure-Python engine')
needs_weights = pytest.mark.skipif(not WEIGHTS, reason='local T9 + P1 + t12s weights absent')


# ------------------------------------------------------------------------------------------------ pure
def test_p1et_t12s_is_the_served_default():
    from catan_ai import api
    from catan_ai.bots import OPENHEX_TUNED_P1_T12S
    assert api.T12S_POLICY == SERVED and api.ET_FALLBACK_POLICY == P1ET
    assert api.TUNED_FALLBACK_POLICY == 'planner_pv2_tiles_va_p1' and api.T12S_WEIGHTS_UNAVAILABLE == T12S_REASON
    for group in (api.CHECKPOINT_POLICIES, api.VALUE_WEIGHT_POLICIES, api.PLACEMENT_WEIGHT_POLICIES):
        assert SERVED in group and P1ET in group
    assert SERVED in api.NewGame.model_fields['opponent'].annotation.__args__[0].__args__
    assert OPENHEX_TUNED_P1_T12S == {SERVED: 'ET'}
    assert issubclass(ot.OpenHexTunedP1T12sPlanner, ot.OpenHexTunedP1Planner)


def test_release_pin_equals_the_meta_and_the_dev_pin():
    """The release pin, the committed release meta, the DEV export's meta and the arena declaration's arm pin all
    name the same .pt and the same npz bytes."""
    meta = json.loads((CK / 'value_tiles_va_t12s.meta.json').read_text())
    dev_meta = json.loads((CK / 'value_tiles_dev_t12s.meta.json').read_text())
    pin = json.loads((ROOT / 'experiments' / 'openhex-p1et-t12-dev.json').read_text())['arm_pins']['t12s']
    assert vas.RELEASE_NPZ == RELEASED and vas.T12_ARMS == {'t12s': T12S_PT}
    assert meta['npz_sha256'] == dev_meta['npz_sha256'] == pin['npz_sha256'] == vas.RELEASE_NPZ['t12s'] == T12S_NPZ
    assert meta['pt_sha256'] == dev_meta['pt_sha256'] == pin['pt_sha256'] == vas.T12_ARMS['t12s'] == T12S_PT
    assert meta['value_arm'] == 't12s' and 'dev_screen' not in meta  # a release export, not the DEV stem
    assert meta['arrays'] == dev_meta['arrays'] and meta['parity_max_abs_diff'] < 1e-4
    # the DEV loader still admits the promoted arm's own bytes, but no other release (e.g. T9 posing as t12s)
    from catan_ai.dev_value_arms import check_pin
    check_pin('t12s', dict(pin), 'test')
    with pytest.raises(ValueError, match='release export'):
        check_pin('t12s', dict(pin, npz_sha256=RELEASED['t9']), 'test')
    with pytest.raises(ValueError, match='release export'):
        check_pin('t12a', dict(pin, arm='t12a'), 'test')


# ------------------------------------------------------------------------------------------------ serving (synthetic)
@python_only
def test_served_when_every_weight_verifies(served_tmp, monkeypatch, tmp_path):
    from catan_ai import api
    _, shas = served_tmp
    monkeypatch.setattr(ot.OpenHexTunedPlanner, '_load_clone', lambda *a, **k: pytest.fail('clone loaded'))
    client = _client()
    assert client.get('/api/bots').json() == {
        'default': SERVED, 'served': 'planner_hybrid_158k', 'served_available': False, 'fallback_reason': api.BOTH_UNAVAILABLE,
        'fallback_detail': 'planner_hybrid_158k unavailable (FileNotFoundError), planner_hybrid_205 unavailable (FileNotFoundError)', 'checkpoint_available': True, 'p1et_available': True, 'p1_available': True,
        't9_available': True, 'tiles_available': True}
    created = client.post('/api/games', json={'seed': 4}).json()
    assert created['opponent'] == SERVED
    session = api.sessions[created['game_id']]
    for bot in session.bots.values():
        assert type(bot).__name__ == 'OpenHexTunedP1_T12S_ET' and isinstance(bot, ot.OpenHexTunedP1T12sPlanner)
        assert (bot.E, bot.T, bot.A, bot.clone_status) == (True, True, False, 'off')
        assert bot.net.meta['npz_sha256'] == shas['t12s'] and bot.setup_net.meta['npz_sha256'] == shas['p1']
    assert session.metadata['value_sha256'] == shas['t12s'] and session.metadata['placement_sha256'] == shas['p1']
    for name in (P1ET, 'planner_pv2_tiles_va_p1'):  # the previous defaults stay selectable by name
        named = client.post('/api/games', json={'seed': 4, 'opponent': name}).json()
        assert named['opponent'] == name and api.sessions[named['game_id']].metadata['value_sha256'] == shas['t9']


@python_only
@pytest.mark.parametrize('damage, detail', [
    ('missing', "FileNotFoundError: [Errno 2] No such file or directory: 'value_tiles_va_t12s.meta.json'"),
    ('corrupt', 'ValueError: tiles value weights do not match their metadata'),
    ('other_export', 'ValueError: t12s value weights were not exported from the DEV-pinned checkpoint'),
    ('unreleased', None),
])
def test_unverified_t12s_weights_fall_back_to_p1et_visibly(served_tmp, monkeypatch, tmp_path, damage, detail):
    from catan_ai import api
    from test_serve_tiles import REAL_T9_STEM, write_synthetic_tiles
    stems, shas = served_tmp
    stem = stems['t12s']
    if damage == 'missing':
        Path(f'{stem}.npz').unlink()
        Path(f'{stem}.meta.json').unlink()
    elif damage == 'corrupt':
        p1_serving._corrupt(stem)
    elif damage == 'other_export':  # a self-consistent export of another .pt (T9's metadata) is not t12s
        write_synthetic_tiles(stem, seed=13, meta_from=REAL_T9_STEM)
    else:  # self-consistent, carries the t12s labels, but is not the released bytes
        monkeypatch.setitem(vas.RELEASE_NPZ, 't12s', T12S_NPZ)
        detail = f'ValueError: value_tiles_va_t12s: npz {shas["t12s"]} is not the released export {T12S_NPZ}'
    client = _client()
    info = client.get('/api/bots').json()
    assert info == {
        'default': P1ET, 'served': 'planner_hybrid_158k', 'served_available': False, 'fallback_reason': T12S_REASON,
        'fallback_detail': detail, 'checkpoint_available': True, 'p1et_available': True, 'p1_available': True,
        't9_available': True, 'tiles_available': True}
    assert str(tmp_path) not in json.dumps(info)
    created = client.post('/api/games', json={'seed': 4}).json()
    assert created['opponent'] == P1ET
    session = api.sessions[created['game_id']]
    assert all(type(bot).__name__ == 'OpenHexTunedP1_ET' for bot in session.bots.values())
    assert session.metadata['value_sha256'] == shas['t9']
    records = tmp_path / 'records'
    count = len(list(records.glob('*.json')))
    assert client.post('/api/games', json={'seed': 4, 'opponent': SERVED}).status_code == 503
    assert len(list(records.glob('*.json'))) == count
    from catan_ai.bots import make_policy
    with pytest.raises((OSError, ValueError)):
        make_policy(SERVED, 1)


@python_only
def test_each_link_below_falls_in_order(served_tmp, monkeypatch, tmp_path):
    """With the t12s weights present, a missing table, then P1, T9 and tiles weights each give their own reason."""
    stems, _ = served_tmp
    client = _client()
    monkeypatch.setattr(ot, 'ACCEPTANCE_TABLE', tmp_path / 'absent-table.json')
    steps = [(None, 'planner_pv2_tiles_va_p1', 'OpenHex trade-acceptance table missing or unverified'),
             ('p1', 'planner_pv2_tiles_va_t9', 'P1 placement weights missing or unverified'),
             ('t9', 'planner_pv2_tiles', 'T9 value weights missing or unverified'),
             ('tiles', 'planner_offer_accept', 'Tiles value weights missing or unverified')]
    for removed, default, reason in steps:
        if removed:
            Path(f'{stems[removed]}.npz').unlink()
        info = client.get('/api/bots').json()
        assert (info['default'], info['served_available'], info['fallback_reason'], info['p1et_available']) == (
            default, False, reason, False)
        assert client.post('/api/games', json={'seed': 4}).json()['opponent'] == default
        assert client.post('/api/games', json={'seed': 4, 'opponent': SERVED}).status_code == 503


@python_only
def test_restart_recovery_checks_the_t12s_weights(served_tmp):
    from catan_ai import api
    from test_serve_tiles import REAL_T12S_STEM, write_synthetic_tiles
    stems, shas = served_tmp
    client = _client()
    created = client.post('/api/games', json={'seed': 9, 'human_seat': 3}).json()
    game_id = created['game_id']
    record = api.pilot_store.load(game_id)
    assert record['opponent'] == SERVED and record['value_sha256'] == shas['t12s'] and len(record['trace']) > 0
    api.sessions.clear()
    assert client.get(f'/api/games/{game_id}').status_code == 200
    api.sessions.clear()
    write_synthetic_tiles(stems['t12s'], seed=14, meta_from=REAL_T12S_STEM)  # other, self-consistent t12s weights
    api._value_weights_cache.clear()
    assert client.get(f'/api/games/{game_id}').status_code == 409


# ------------------------------------------------------------------------------------------------ real weights
@python_only
@needs_weights
def test_real_weights_serve_p1et_t12s(tmp_path, monkeypatch):
    from catan_ai import api
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'records'))
    assert hashlib.sha256((CK / 'value_tiles_va_t12s.npz').read_bytes()).hexdigest() == T12S_NPZ
    api._value_weights_cache.clear()
    api.sessions.clear()
    try:
        client = _client()
        info = client.get('/api/bots').json()
        assert (info['default'], info['served_available'], info['fallback_reason']) == (SERVED, False, api.BOTH_UNAVAILABLE)
        created = client.post('/api/games', json={'seed': 4}).json()
        assert created['opponent'] == SERVED
        session = api.sessions[created['game_id']]
        assert (session.metadata['value_sha256'], session.metadata['placement_sha256']) == (T12S_NPZ, RELEASED['p1'])
        for bot in session.bots.values():
            assert bot.admission_identity() == {
                'switches': 'ET', 'clone_status': 'off', 'acceptance_table_sha256': ot.ACCEPTANCE_TABLE_SHA256,
                'value_arm': 't12s', 'value_npz_sha256': T12S_NPZ}
    finally:
        api.sessions.clear()
        api._value_weights_cache.clear()


@python_only
@needs_weights
def test_served_decisions_read_the_observation_only():
    """Redealing the other seats' hidden hands, development cards and the deck changes no decision of the served
    bot, setup placements and offers included (the observation it reads is unchanged)."""
    from test_openhex_tuned import _scramble
    from catan_ai.bots import make_policy
    rng = random.Random(12)
    pol = [make_policy(SERVED, 79 * 31 + s) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], 79)
    checked, phases = 0, set()
    while game.winner is None and checked < 60:
        seat = game.current
        view = Observation.for_policy(game, seat, pol[seat])
        if view.phase.startswith('setup_settlement') or view.phase in (
                'actions', 'trade_response', 'discard', 'robber', 'steal'):
            v2 = Observation.for_policy(_scramble(game, seat, rng), seat, pol[seat])
            assert v2.players[(seat + 1) % 4].resources is None
            a = make_policy(SERVED, 5).choose(view, seat)
            b = make_policy(SERVED, 5).choose(v2, seat)
            assert a == b, (view.phase, a, b)
            checked += 1
            phases.add(view.phase)
        game.apply(seat, pol[seat].choose(view, seat))
    assert checked >= 30 and 'actions' in phases and any(p.startswith('setup') for p in phases)


@python_only  # the committed economic checkpoint is bound to the pure-Python engine (Cython runs bind a local one)
@needs_weights
@pytest.mark.skipif(not DEV_EXPORT, reason='local T12 DEV export value_tiles_dev_t12s absent')
@pytest.mark.parametrize('seed', [9730000, 9730001])
def test_identical_to_the_arena_candidate_over_a_full_game(seed, monkeypatch):
    """Four served bots and four arena candidates (planner_pv2_tiles_p1et_t12dev, arm t12s) on the same seeds in
    lockstep: same npz bytes, and every decision of a full game identical."""
    from catan_ai import openhex_p1et_t12 as pt
    from catan_ai.bots import make_policy
    monkeypatch.setenv(pt.ARM_ENV, 't12s')
    served = [make_policy(SERVED, seed * 31 + s) for s in range(4)]
    arena = [make_policy(ARENA, seed * 31 + s) for s in range(4)]
    for a, b in zip(served, arena):
        assert type(b) is pt.P1ETT12DevPlanner and b.dev_pin['arm'] == 't12s'
        assert a.net.meta['npz_sha256'] == b.net.meta['npz_sha256'] == T12S_NPZ
        assert a.setup_net.meta['npz_sha256'] == b.setup_net.meta['npz_sha256'] == RELEASED['p1']
        assert (a.E, a.T, a.A) == (b.E, b.T, b.A) == (True, True, False)
    game = Game.new([f'p{s}' for s in range(4)], seed)
    decisions = 0
    while game.winner is None and game.turn < 500:
        seat = game.current
        x = served[seat].choose(Observation.for_policy(game, seat, served[seat]), seat)
        y = arena[seat].choose(Observation.for_policy(game, seat, arena[seat]), seat)
        assert x == y, (decisions, game.phase, x, y)
        game.apply(seat, x)
        decisions += 1
    assert game.winner is not None and decisions > 100
    assert [b.stats for b in served] == [b.stats for b in arena]


@pytest.fixture(autouse=True)
def without_joint_exports(tmp_path, monkeypatch):
    # Exercise the legacy fallback chain even on a host with release 13 installed.
    from catan_ai import hybrid_serving
    monkeypatch.setattr(hybrid_serving, 'CHECKPOINTS', tmp_path / 'no-joint')
