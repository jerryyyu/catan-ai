"""The ladder daemon's release table: which seat each ``--release`` launches, and what every game records about it."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import openhex_daemon
from tools.openhex import decide_counted as dc
from tools.openhex.decide import POLICY, Bridge

HYBRID, D12 = 'planner_hybrid_158k', 'planner_hybrid_158k_d12'



def test_release24_seat_is_release23_plus_the_screened_look_ahead(monkeypatch):
    """``--release r24`` is the arm ``gs-look`` of #670; its control is Release 23. Every table agrees with Release 23's, and
    look-ahead comes on top. Release 23 is unchanged, and the default stays Release 14."""
    import random
    from scripts import lookahead as la
    od = openhex_daemon
    r23, r24 = od.RELEASES['r23'].seat, od.RELEASES['r24'].seat
    assert od.LADDER_RELEASE == 'r14' and (r24.stem, r24.turn_net) == (r23.stem, r23.turn_net)
    screen = json.loads((ROOT / 'experiments' / 'r23-lookahead-gs.json').read_text())
    look, note = screen['setting'], screen['look_ahead_artifacts']['fast network']
    assert (la.SIMS, la.WEIGHT) == (look['playouts'], look['weight']) and la.NET_SHA256 in note
    assert json.loads((ROOT / 'checkpoints' / 'fastroll-1m.meta.json').read_text())['sha256'] == la.NET_SHA256
    assert la.sources() == la.SOURCES_SHA256                # the committed library sources are the screened ones
    assert od.value_net(r24) == {**od.value_net(r23), 'lookahead': {
        'playouts': 64, 'weight': .5, 'gap': .15, 'top': 5, 'horizon': 1,
        'playout_net_sha256': la.NET_SHA256, 'library_sources_sha256': la.SOURCES_SHA256}}
    built = []
    monkeypatch.setattr(la, 'make_release24_planner', lambda *a, live=False: built.append((*a, live)) or 'bot')
    assert od.seat_factory(r24)(11) == 'bot'
    (stem, rng, dtype, live), = built
    assert live and (stem, dtype) == ('checkpoints/value-c02v', 'float64') and rng.getstate() == random.Random(11).getstate()


def test_release24_refuses_an_incomplete_or_changed_set_before_anything_loads(tmp_path, monkeypatch):
    from scripts import lookahead as la, two_nets
    monkeypatch.setattr(two_nets, 'check_pair', lambda stem: None)          # its own tests: test_two_nets.py
    monkeypatch.setattr(la, 'make_look_planner', lambda *a, **k: type('Seat', (), {})())
    monkeypatch.setattr(la, 'library', lambda: None)
    net, lib = tmp_path / 'net.bin', tmp_path / 'lib.dylib'
    monkeypatch.setattr(la, 'NET', net)
    monkeypatch.setattr(la, 'LIBRARY', lib)
    build = lambda: openhex_daemon.seat_factory(openhex_daemon.RELEASES['r24'].seat)(3)  # noqa: E731
    with pytest.raises(FileNotFoundError):
        build()
    net.write_bytes(b'another network')
    with pytest.raises(ValueError, match='not the pinned playout network'):
        build()
    monkeypatch.setattr(la, 'NET_SHA256', la._sha(net))
    with pytest.raises(FileNotFoundError, match='build it with'):
        build()
    lib.write_bytes(b'library')
    note = lib.with_suffix('.json')
    for sources, binary in (('older sources', la._sha(lib)), (la.SOURCES_SHA256, 'another binary')):
        note.write_text(json.dumps({'sources': sources, 'binary': binary}))
        with pytest.raises(ValueError, match='was not built from these sources'):
            build()
    note.write_text(json.dumps({'sources': la.SOURCES_SHA256, 'binary': la._sha(lib)}))
    assert build().look_live
    assert not la.make_release24_planner('checkpoints/value-c02v', None).look_live      # only the daemon plays on after a failed playout
    monkeypatch.setattr(la, 'sources', lambda: 'changed since the screen')
    with pytest.raises(ValueError, match='not the playout sources'):
        build()


@pytest.mark.parametrize('release, policy, count_flag, want', [
    (None, None, False, ('r14', D12, True)), ('r14', None, False, ('r14', D12, True)),
    ('r24', None, False, ('r24', D12, True)), ('r13', None, False, ('r13', HYBRID, False)),
    ('t9', None, False, ('t9', POLICY, False)), (None, HYBRID, False, (None, HYBRID, False)),
    (None, HYBRID, True, (None, HYBRID, True)),
])
def test_resolve_seat(release, policy, count_flag, want):
    name, seat = openhex_daemon.resolve_seat(release, policy, count_flag)
    assert (name, seat.policy, seat.counted) == want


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


@pytest.mark.parametrize('release', [None, *openhex_daemon.RELEASES])
def test_a_release_launches_its_own_seat(monkeypatch, release):
    """Every counted release launches the non-strict counted seat; the two oldest keep the snapshot bridge."""
    seen = _launch(monkeypatch, ['--release', release] if release else ['--mode', '4p', '--games', '1'])
    release, bridge = release or 'r14', seen['bridge']
    seat = openhex_daemon.RELEASES[release]
    assert seen['release'] == release and bridge.policy_name == seat.policy
    assert type(bridge) is (dc.CountedBridge if seat.counted else Bridge)
    assert not getattr(bridge, 'strict', False)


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


@pytest.mark.parametrize('release', [name for name, r in openhex_daemon.RELEASES.items() if r.counted])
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

    bridge = dc.CountedBridge(D12, events_for=lambda game_id: None, strict=False)
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', Driver)
    openhex_daemon.run(Client(), bridge, games=1, records=tmp_path, log=lambda *_: None, release=release)
    meta = json.loads((tmp_path / 'g1' / 'meta.json').read_text())
    assert meta['release'] == release and meta['policy'] == 'planner_hybrid_158k_d12'
    assert meta['card_counting'] == dc.IDENTITY
    assert meta.get('value_net') == openhex_daemon.value_net(openhex_daemon.RELEASES[release].seat)
