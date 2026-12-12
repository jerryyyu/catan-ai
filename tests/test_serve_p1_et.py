"""planner_pv2_tiles_va_p1_oh_et (P1 + expansion + acceptance-weighted trading, no clone accept head) was the served
default from 2026-12-10 (owner promotion, Jerry, on the OpenHex arena DEV experiments/openhex-p1-et-dev.json) until
P1+E+T+t12s (2026-12-11, tests/test_serve_p1et_t12s.py); it is now the first fallback (t12s weights missing or
unverified) and stays selectable by name.

Chain: P1+E+T+t12s -> P1+E+T -> planner_pv2_tiles_va_p1 (trade-acceptance table missing or unverified) -> planner_pv2_tiles_va_t9 ->
planner_pv2_tiles -> planner_offer_accept -> Tactical. P1+E+T needs exactly P1's weights plus the committed table
(pinned by openhex_tuned.ACCEPTANCE_TABLE_SHA256); it never loads the daddy-o clone. The P1-link tests live in
tests/test_p1_t10_serving.py; with E and T off the planner is P1 action for action
(tests/test_openhex_p1_et.py::test_all_switches_off_is_p1_action_for_action).
"""
import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
np = pytest.importorskip('numpy')
from catan_ai import openhex_tuned as ot  # noqa: E402
from catan_ai import value_arms_serving as vas  # noqa: E402
from catan_ai.engine import BACKEND, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
import test_p1_t10_serving as p1_serving  # noqa: E402

_client = p1_serving._client
served_tmp = p1_serving.served_tmp  # the P1 serving fixture: synthetic tiles, T9 and P1 exports, released

SERVED = 'planner_pv2_tiles_va_p1_oh_et'   # the previous default; tests below name it explicitly
NEW_SERVED = 'planner_pv2_tiles_va_p1_oh_et_t12s'
P1 = 'planner_pv2_tiles_va_p1'
TABLE_REASON = 'OpenHex trade-acceptance table missing or unverified'
# experiments/openhex-trade-acceptance.json as the DEV scored it (acceptance_table_sha256 in the
# openhex-p1-et-dev-v1 receipts f1-p1-et.json and f1-p1.json).
DEV_TABLE_SHA256 = '55cee68d4a221a4139302aeafc9d6af8de677d788c7745750d6905f347a98fd8'
RELEASED = {'t9': 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5',
            'p1': '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655'}
WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
python_only = pytest.mark.skipif(BACKEND != 'python', reason='the served binding is for the pure-Python engine')
needs_weights = pytest.mark.skipif(not WEIGHTS, reason='local T9 + P1 weights absent')


# ------------------------------------------------------------------------------------------------ pure
def test_p1_et_is_the_first_fallback_of_the_served_default():
    from catan_ai import api
    assert api.T12S_POLICY == NEW_SERVED and api.ET_FALLBACK_POLICY == SERVED and api.TUNED_FALLBACK_POLICY == P1
    assert api.PLACEMENT_FALLBACK_POLICY == 'planner_pv2_tiles_va_t9' and api.ACCEPTANCE_UNAVAILABLE == TABLE_REASON
    for group in (api.CHECKPOINT_POLICIES, api.VALUE_WEIGHT_POLICIES, api.PLACEMENT_WEIGHT_POLICIES):
        assert SERVED in group
    assert SERVED in api.NewGame.model_fields['opponent'].annotation.__args__[0].__args__


def test_served_name_is_the_arena_candidate_with_e_and_t_only():
    from catan_ai.bots import OPENHEX_TUNED_P1
    assert OPENHEX_TUNED_P1[SERVED] == 'ET'
    dev = json.loads((ROOT / 'experiments' / 'openhex-p1-et-dev.json').read_text())
    assert {m['candidate'] for m in dev['matchups']} >= {f'ours:{SERVED}'}
    # the constants the DEV declared (experiments/openhex-tuned-dev.json, unchanged for the P1 DEV)
    assert (ot.SETTLE_MARGIN, ot.ROAD_WEIGHT, ot.DISTANCE_DECAY, ot.MAX_DISTANCE, ot.NEW_TYPE_PIPS) == (
        .25, .05, .6, 3, 1.0)
    assert (ot.RACE_FACTOR, ot.OH_OFFER_MARGIN, ot.OFFERS_PER_TURN, ot.OFFER_SHAPES) == (
        (1.0, .5, .2), .05, 3, ('1:1', '2:1', '1+1:1'))


def test_acceptance_table_is_pinned_to_the_dev_bytes(tmp_path, monkeypatch):
    assert ot.ACCEPTANCE_TABLE_SHA256 == DEV_TABLE_SHA256
    assert hashlib.sha256(ot.ACCEPTANCE_TABLE.read_bytes()).hexdigest() == DEV_TABLE_SHA256
    assert ot.load_acceptance()['1:1']['p'] > 0
    copy = tmp_path / 'table.json'
    copy.write_bytes(ot.ACCEPTANCE_TABLE.read_bytes() + b'\n')
    with pytest.raises(ValueError, match='pinned acceptance table'):
        ot.load_acceptance(copy)


# ------------------------------------------------------------------------------------------------ serving (synthetic)
@python_only
def test_p1_et_served_when_weights_and_table_verify_and_never_loads_the_clone(served_tmp, monkeypatch, tmp_path):
    from catan_ai import api
    _, shas = served_tmp
    # the A switch is off: a strict arena flag and a missing clone change nothing, and the loader is never called
    monkeypatch.setenv(ot.STRICT_ENV, '1')
    monkeypatch.setattr(ot, 'CLONE_STEM', tmp_path / 'absent-clone')
    monkeypatch.setattr(ot.OpenHexTunedPlanner, '_load_clone', lambda *a, **k: pytest.fail('clone loaded'))
    client = _client()
    info = client.get('/api/bots').json()
    assert (info['default'], info['served'], info['served_available'], info['fallback_reason']) == (
        NEW_SERVED, api.SERVED_POLICY, False, api.BOTH_UNAVAILABLE)
    assert info['p1et_available'] is True and info['p1_available'] is True and info['t9_available'] is True
    created = client.post('/api/games', json={'seed': 4, 'opponent': SERVED}).json()
    assert created['opponent'] == SERVED
    session = api.sessions[created['game_id']]
    for bot in session.bots.values():
        assert type(bot).__name__ == 'OpenHexTunedP1_ET' and (bot.E, bot.T, bot.A) == (True, True, False)
        assert bot.clone_status == 'off' and not hasattr(bot, 'clone')
    assert session.metadata['value_sha256'] == shas['t9'] and session.metadata['placement_sha256'] == shas['p1']


@python_only
@pytest.mark.parametrize('damage', ['missing', 'changed'])
def test_unverified_table_falls_back_to_p1_visibly(served_tmp, monkeypatch, tmp_path, damage):
    from catan_ai import api
    table = tmp_path / 'openhex-trade-acceptance.json'
    if damage == 'changed':
        table.write_bytes(ot.ACCEPTANCE_TABLE.read_bytes() + b' ')
    monkeypatch.setattr(ot, 'ACCEPTANCE_TABLE', table)
    client = _client()
    info = client.get('/api/bots').json()
    assert (info['default'], info['served'], info['served_available'], info['fallback_reason']) == (
        P1, api.SERVED_POLICY, False, TABLE_REASON)
    assert info['p1_available'] is True and info['p1et_available'] is False and str(tmp_path) not in info['fallback_detail']
    assert info['fallback_detail'].startswith('FileNotFoundError' if damage == 'missing' else 'ValueError')
    created = client.post('/api/games', json={'seed': 4}).json()
    assert created['opponent'] == P1
    assert all(type(bot) is vas.PlacementValuePlanner for bot in api.sessions[created['game_id']].bots.values())
    records = tmp_path / 'records'
    count = len(list(records.glob('*.json')))
    for name in (NEW_SERVED, SERVED):
        assert client.post('/api/games', json={'seed': 4, 'opponent': name}).status_code == 503
    assert len(list(records.glob('*.json'))) == count


@python_only
def test_restart_recovery_replays_a_served_game(served_tmp):
    from catan_ai import api
    client = _client()
    created = client.post('/api/games', json={'seed': 9, 'human_seat': 3, 'opponent': SERVED}).json()
    game_id = created['game_id']
    record = api.pilot_store.load(game_id)
    assert record['opponent'] == SERVED and len(record['trace']) > 0
    api.sessions.clear()
    assert client.get(f'/api/games/{game_id}').status_code == 200


# ------------------------------------------------------------------------------------------------ real weights
@python_only
@needs_weights
def test_real_weights_serve_the_arena_bot(tmp_path, monkeypatch):
    """A new API game naming planner_pv2_tiles_va_p1_oh_et gets exactly the arena's bot (class, switches, nets)."""
    from catan_ai import api
    from catan_ai.bots import make_policy
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'records'))
    api._value_weights_cache.clear()
    api.sessions.clear()
    try:
        client = _client()
        info = client.get('/api/bots').json()
        assert info['default'] in (NEW_SERVED, SERVED) and info['p1et_available'] is True
        created = client.post('/api/games', json={'seed': 4, 'opponent': SERVED}).json()
        assert created['opponent'] == SERVED
        session = api.sessions[created['game_id']]
        assert (session.metadata['value_sha256'], session.metadata['placement_sha256']) == (RELEASED['t9'], RELEASED['p1'])
        arena = ot.make('ET', random.Random(1), base='p1')
        for bot in session.bots.values():
            assert type(bot).__mro__[1:] == type(arena).__mro__[1:] and type(bot).__name__ == 'OpenHexTunedP1_ET'
            assert bot.admission_identity() == arena.admission_identity() == {
                'switches': 'ET', 'clone_status': 'off', 'acceptance_table_sha256': DEV_TABLE_SHA256}
            assert bot.net.meta['npz_sha256'] == RELEASED['t9'] and bot.setup_net.meta['npz_sha256'] == RELEASED['p1']
        assert type(make_policy(SERVED, 1)).__mro__[1:] == type(arena).__mro__[1:]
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
    rng = random.Random(11)
    pol = [make_policy(SERVED, 73 * 31 + s) for s in range(4)]
    game = Game.new([f'p{s}' for s in range(4)], 73)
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


@pytest.fixture(autouse=True)
def without_joint_exports(tmp_path, monkeypatch):
    # Exercise the legacy fallback chain even on a host with release 13 installed.
    from catan_ai import hybrid_serving
    monkeypatch.setattr(hybrid_serving, 'CHECKPOINTS', tmp_path / 'no-joint')
