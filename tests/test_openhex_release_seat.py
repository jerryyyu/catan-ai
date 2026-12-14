"""Release 14 is the default OpenHex ladder seat and Release 15 (Release 14 with the t15c value net) the opt-in
``--release r15`` seat pending its ladder bot; Release 14, 13 and T9 stay constructible for rollback."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import openhex_daemon  # noqa: E402
from tools.openhex import decide_counted as dc  # noqa: E402
from tools.openhex.decide import POLICY, Bridge  # noqa: E402


def test_production_ladder_seat_is_release14():
    from catan_ai import bots, hybrid_serving as hs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r14'] == (dc.R14_POLICY, True) == ('planner_hybrid_158k_d12', True)
    assert bots.DEVCARD[dc.R14_POLICY] == 'D1+D2'
    # the arena's R14 seat runs the same policy on the same Release 13 stem
    assert dc.seat_policy('make_r14_seat', dc.R14_STEM) == dc.R14_POLICY
    # rollback seats: Release 13 is still hybrid_serving's pinned PRIMARY; T9 is the bridge default
    assert openhex_daemon.LADDER_SEATS['r13'] == (hs.PRIMARY, False) == ('planner_hybrid_158k', False)
    assert openhex_daemon.LADDER_SEATS['t9'] == (POLICY, False)
    assert hs.PRIMARY in hs.RELEASES and hs.RELEASES[hs.PRIMARY][0] == 'u158'


def test_release15_seat_is_release14_with_the_t15c_net():
    """``--release r15`` is the screened R15 arena seat: the R14 policy (counted, D1+D2) with the pinned t15c net.
    The default stays Release 14 until the Release 15 ladder bot is registered (Jerry, 2026-12-14)."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r15'] == (dc.R14_POLICY, True) == (vs.R14_BASE, True)
    assert openhex_daemon.LADDER_VALUE_SWAP == {'r15': 'checkpoints/value-t15c'}
    assert vs.FACTORY_BASES['make_r15_seat'] == dc.R14_POLICY
    assert openhex_daemon.value_net('r15') == {
        'stem': 'checkpoints/value-t15c', 'value_arm': 't15c',
        'npz_sha256': 'e4781540472d6ea5e830e7102cd00ebe7688455c78af0157fd9269680ebee5a9'}
    # the screened candidate's spec (experiments/r15-heldout.json) names the same factory and stem
    heldout = json.loads((ROOT / 'experiments' / 'r15-heldout.json').read_text())
    assert heldout['candidate'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t15c'
    assert heldout['artifacts']['value']['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]
    for release in ('r14', 'r13', 't9', None):
        assert openhex_daemon.seat_factory(release) is None and openhex_daemon.value_net(release) is None


@pytest.mark.parametrize('release, policy, counting, count_flag, want', [
    (None, None, False, False, ('r14', 'planner_hybrid_158k_d12', True)),
    ('r14', None, False, False, ('r14', 'planner_hybrid_158k_d12', True)),
    ('r15', None, False, False, ('r15', 'planner_hybrid_158k_d12', True)),
    ('r13', None, False, False, ('r13', 'planner_hybrid_158k', False)),
    ('t9', None, False, False, ('t9', POLICY, False)),
    (None, 'planner_hybrid_158k', False, False, (None, 'planner_hybrid_158k', False)),
    (None, 'planner_hybrid_158k', True, True, (None, 'planner_hybrid_158k', True)),
])
def test_resolve_seat(release, policy, counting, count_flag, want):
    assert openhex_daemon.resolve_seat(release, policy, count_flag) == want


class _Stop(Exception):
    pass


def _launch(monkeypatch, argv):
    """Run ``main`` up to the ladder loop; return the bridge it built and run()'s keyword arguments."""
    seen = {}
    monkeypatch.setattr(openhex_daemon, 'LadderClient', lambda key, base: object())
    monkeypatch.setattr(openhex_daemon, 'warm', lambda bridge: {'policy': bridge.policy_name})

    def run(client, bridge, **kw):
        seen.update(bridge=bridge, **kw)
        raise _Stop
    monkeypatch.setattr(openhex_daemon, 'run', run)
    with pytest.raises(_Stop):
        openhex_daemon.main(['--api-key', 'K', *argv])
    return seen


def test_default_launch_is_the_non_strict_counted_release14_seat(monkeypatch):
    seen = _launch(monkeypatch, ['--mode', '4p', '--games', '1'])
    bridge = seen['bridge']
    assert isinstance(bridge, dc.CountedBridge) and bridge.strict is False
    assert bridge.policy_name == 'planner_hybrid_158k_d12' and seen['release'] == 'r14'
    assert bridge.factory is None


def test_release15_launch_is_the_non_strict_counted_seat_with_the_swap_factory(monkeypatch):
    seen = _launch(monkeypatch, ['--release', 'r15', '--mode', '4p', '--games', '1'])
    bridge = seen['bridge']
    assert isinstance(bridge, dc.CountedBridge) and bridge.strict is False
    assert bridge.policy_name == 'planner_hybrid_158k_d12' and seen['release'] == 'r15'
    assert bridge.factory is not None


@pytest.mark.parametrize('release, policy', [('r13', 'planner_hybrid_158k'), ('t9', POLICY)])
def test_rollback_seats_use_the_snapshot_bridge(monkeypatch, release, policy):
    seen = _launch(monkeypatch, ['--release', release])
    bridge = seen['bridge']
    assert type(bridge) is Bridge and bridge.policy_name == policy and seen['release'] == release
    assert bridge.factory is None


def test_release14_stays_a_rollback_seat(monkeypatch):
    seen = _launch(monkeypatch, ['--release', 'r14'])
    bridge = seen['bridge']
    assert isinstance(bridge, dc.CountedBridge) and bridge.strict is False and bridge.factory is None
    assert bridge.policy_name == 'planner_hybrid_158k_d12' and seen['release'] == 'r14'


def test_count_cards_only_with_policy(monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        openhex_daemon.main(['--api-key', 'K', '--release', 'r13', '--count-cards'])
    assert exit_info.value.code == 2
    with pytest.raises(SystemExit):
        openhex_daemon.main(['--api-key', 'K', '--release', 'r13', '--policy', 'planner_hybrid_158k'])
    seen = _launch(monkeypatch, ['--policy', 'planner_hybrid_158k', '--count-cards'])
    assert isinstance(seen['bridge'], dc.CountedBridge) and seen['bridge'].strict is False
    assert seen['release'] is None


@pytest.mark.parametrize('exc', [RuntimeError('GET events: HTTP 503 {"secret": "payload"}'), OSError('reset')])
def test_ladder_counting_falls_back_with_a_sanitized_reason(exc):
    """The live seat is non-strict: a failed event-stream read plays the pinned snapshot and the reply names only
    the exception class (the arena's held-out seat was strict and never fell back)."""
    class Inner:
        def __init__(self):
            self.seen = []

        def choose(self, view, seat):
            self.seen.append(view)
            return 'ok'

    class Snapshot:
        events = ({'action': {'type': 'openhex_hands'}},)

    def read():
        raise exc
    inner, view = Inner(), Snapshot()
    policy = dc.CountedPolicy(inner, read, strict=False)
    assert policy.choose(view, 0) == 'ok' and inner.seen == [view]
    assert policy.last == {'identity': dc.IDENTITY, 'fallback': type(exc).__name__}
    assert 'payload' not in json.dumps(policy.last)


@pytest.mark.parametrize('release', ['r14', 'r15'])
def test_release_is_recorded_per_game(tmp_path, monkeypatch, release):
    """Each ladder game's meta.json names the release and the counting identity (verification reads these)."""
    class Client:
        def __init__(self):
            self.calls = 0

        def active_games(self):
            return [{'id': 'g1'}]

        def get_state(self, game_id):
            return {'game': {'winner': None}}

        def leave_queue(self, mode):
            pass

    class Driver:
        def __init__(self, *a, **k):
            self.stats = {}

        def run(self):
            return {'end_reason': 'completed', 'timeouts': 0, 'rejected': 0, 'fallbacks': 0, 'decisions': 0,
                    'think_ms': [], 'server_refused': 0, 'ambiguous_writes': 0, 'removed': False,
                    'log_verified': True}

    bridge = dc.CountedBridge(dc.R14_POLICY, events_for=lambda game_id: None, strict=False)
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', Driver)
    openhex_daemon.run(Client(), bridge, games=1, records=tmp_path, log=lambda *_: None, release=release)
    meta = json.loads((tmp_path / 'g1' / 'meta.json').read_text())
    assert meta['release'] == release and meta['policy'] == 'planner_hybrid_158k_d12'
    assert meta['card_counting'] == dc.IDENTITY
    if release == 'r15':
        assert meta['value_net'] == openhex_daemon.value_net('r15') and meta['value_net']['value_arm'] == 't15c'
    else:
        assert 'value_net' not in meta


@pytest.mark.parametrize('release', ['r14', 'r13'])
def test_release_seat_policies_construct_with_local_weights(release):
    """With the local Release 13 export present, the Release 14 and Release 13 seat policies build (float64,
    the production precision: no arena dtype binding)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai import arena_tiles, bots, hybrid_serving as hs
    if not (hs.CHECKPOINTS / 'u158.npz').exists():
        pytest.skip('needs local Release 13 weights')
    assert arena_tiles.bound_dtype({}) is None
    policy, _ = openhex_daemon.LADDER_SEATS[release]
    try:
        bot = bots.make_policy(policy, 0)
    except ValueError as exc:
        pytest.skip(f'{policy} unavailable locally: {exc}')
    assert bot.joint_sha256 == hs.RELEASES[hs.PRIMARY][1]


def test_t9_rollback_seat_constructs_with_local_weights():
    pytest.importorskip('numpy')
    from catan_ai import bots
    if not (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').exists():
        pytest.skip('needs local T9 weights')
    try:
        bot = bots.make_policy(openhex_daemon.LADDER_SEATS['t9'][0], 0)
    except ValueError as exc:
        pytest.skip(f'{POLICY} unavailable locally: {exc}')
    assert hasattr(bot, 'choose')


def test_release15_seat_constructs_with_local_weights():
    """With the local Release 13 export and the t15c export present, the ``--release r15`` per-game factory builds the
    Release 14 planner with only its value net replaced by t15c, in float64 (no arena dtype binding)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai import arena_tiles, bots, hybrid_serving as hs
    from scripts import value_swap_seat as vs
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    assert arena_tiles.bound_dtype({}) is None
    r15 = openhex_daemon.seat_factory('r15')(7)
    r14 = bots.make_policy(dc.R14_POLICY, 7)
    assert type(r15).__name__ == type(r14).__name__ and r15.cfg == r14.cfg
    assert r15.joint_sha256 == r14.joint_sha256 == hs.RELEASES[hs.PRIMARY][1]
    assert r15.setup_net.meta['npz_sha256'] == r14.setup_net.meta['npz_sha256']
    assert r15.net.meta['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1] != r14.net.meta['npz_sha256']
    assert r15.VALUE_ARM == 't15c'
