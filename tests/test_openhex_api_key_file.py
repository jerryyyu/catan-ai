"""The ladder API key stays out of argv, the cython_run echo, logs and records; per-game counting fallbacks are deltas
(Codex HOLD on #447 @1efff23)."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import cython_run as cr  # noqa: E402
import openhex_daemon  # noqa: E402
from tools.openhex import decide_counted as dc  # noqa: E402

SENTINEL = 'ohx-SENTINEL-7f3c9a1e-do-not-log'

STATS = {'end_reason': 'completed', 'timeouts': 0, 'rejected': 0, 'fallbacks': 0, 'decisions': 1, 'think_ms': [5.0],
         'server_refused': 0, 'ambiguous_writes': 0, 'removed': False, 'log_verified': True}


def _key_file(tmp_path, mode=0o600, text=SENTINEL + '\n'):
    path = tmp_path / 'secrets' / 'API_KEY'
    path.parent.mkdir()
    path.write_text(text)
    os.chmod(path, mode)
    return path


class Client:
    """Offline ladder client: ``games`` active games one after another, then none."""

    def __init__(self, key=None, base=None, games=1):
        self.key, self.ids, self.left = key, [f'g{i}' for i in range(1, games + 1)], []

    def active_games(self):
        return [{'id': self.ids[0]}] if self.ids else []

    def get_state(self, game_id):
        return {'game': {'winner': None, 'id': game_id}}

    def join_queue(self, mode):
        return 200

    def sleep(self, seconds):
        pass

    def leave_queue(self, mode):
        self.left.append(mode)


def _driver(client, fallbacks, interrupt_at=None):
    """SeatDriver stub: game i adds ``fallbacks[i]`` counting fallbacks to the bridge and writes a decision record."""
    played = []

    class Driver:
        def __init__(self, client_, bridge, game_id, record_dir=None, **kw):
            self.bridge, self.game_id, self.record_dir = bridge, game_id, record_dir
            self.stats = dict(STATS)

        def run(self):
            index = len(played)
            played.append(self.game_id)
            self.bridge.counting_fallbacks += fallbacks[index]
            (self.record_dir / 'decisions.jsonl').write_text(json.dumps({'decision': 'turn', 'reply': {}}) + '\n')
            client.ids.pop(0)
            if index == interrupt_at:
                raise KeyboardInterrupt
            return dict(STATS)
    return Driver


# ---- key file -----------------------------------------------------------------------------------------------------

def test_key_file_path_keeps_the_key_out_of_argv_logs_meta_and_records(tmp_path, monkeypatch, capsys):
    key_file = _key_file(tmp_path)
    records = tmp_path / 'records'
    clients = []

    def make_client(key, base):
        clients.append(Client(key, base))
        return clients[-1]
    monkeypatch.setattr(openhex_daemon, 'LadderClient', make_client)
    monkeypatch.setattr(openhex_daemon, 'warm', lambda bridge: {'policy': bridge.policy_name})
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', lambda *a, **k: _driver(clients[0], [0])(*a, **k))
    argv = ['--api-key-file', str(key_file), '--mode', '4p', '--games', '1', '--records', str(records)]
    assert openhex_daemon.main(argv) == 0
    assert clients[0].key == SENTINEL  # read and stripped inside the process
    assert not any(SENTINEL in arg for arg in argv)
    out = capsys.readouterr()
    assert 'g1' in out.out and SENTINEL not in out.out and SENTINEL not in out.err
    written = sorted(p for p in records.rglob('*') if p.is_file())
    assert {p.name for p in written} == {'meta.json', 'summary.json', 'decisions.jsonl'}
    for path in written:
        assert SENTINEL not in path.read_text(), path
    assert json.loads((records / 'g1' / 'meta.json').read_text())['release'] == 'r14'


def test_cython_run_echo_carries_the_key_path_not_the_key(tmp_path, monkeypatch, capsys):
    key_file = _key_file(tmp_path)
    seen = []

    def fake_run(cmd, cwd=None, env=None, capture_output=False, text=False):
        seen.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout='', stderr='')
    monkeypatch.setattr(cr, '_ensure_native_build', lambda env: None)
    monkeypatch.setattr(subprocess, 'run', fake_run)
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    daemon = ['uv', 'run', 'python', 'scripts/openhex_daemon.py', '--api-key-file', str(key_file), '--mode', '4p']
    assert cr.main(['--', *daemon]) == 0
    assert seen[-1] == daemon
    err = capsys.readouterr().err
    assert str(key_file) in err
    assert SENTINEL not in err and not any(SENTINEL in arg for cmd in seen for arg in cmd)
    # control: the back-compat --api-key form is exactly what leaked (the wrapper echoes its child's argv)
    assert cr.main(['--', 'python', 'scripts/openhex_daemon.py', '--api-key', SENTINEL]) == 0
    assert SENTINEL in capsys.readouterr().err


@pytest.mark.parametrize('mode', [0o640, 0o604, 0o644, 0o660])
def test_group_or_world_accessible_key_file_is_refused(tmp_path, monkeypatch, capsys, mode):
    key_file = _key_file(tmp_path, mode=mode)
    monkeypatch.setattr(openhex_daemon, 'LadderClient', lambda key, base: pytest.fail('must not build a client'))
    with pytest.raises(SystemExit) as exit_info:
        openhex_daemon.main(['--api-key-file', str(key_file)])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert 'chmod 600' in err and SENTINEL not in err


@pytest.mark.parametrize('mode', [0o600, 0o400])
def test_owner_only_key_file_is_read_and_stripped(tmp_path, mode):
    assert openhex_daemon.read_api_key(_key_file(tmp_path, mode=mode, text=f'  {SENTINEL}\n\n')) == SENTINEL


def test_empty_missing_and_double_keys_are_refused(tmp_path, capsys):
    with pytest.raises(SystemExit):
        openhex_daemon.main(['--api-key-file', str(_key_file(tmp_path, text='\n'))])
    with pytest.raises(SystemExit):
        openhex_daemon.main(['--api-key-file', str(tmp_path / 'missing')])
    with pytest.raises(SystemExit):
        openhex_daemon.main(['--api-key-file', str(tmp_path / 'secrets' / 'API_KEY'), '--api-key', SENTINEL])
    with pytest.raises(SystemExit):
        openhex_daemon.main(['--mode', '4p'])
    capsys.readouterr()


# ---- per-game counting fallbacks ------------------------------------------------------------------------------------

def _counted_bridge():
    return dc.CountedBridge(dc.R14_POLICY, events_for=lambda game_id: None, strict=False)


def test_counting_fallbacks_are_per_game_deltas(tmp_path, monkeypatch):
    client, bridge, lines = Client(games=2), _counted_bridge(), []
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', _driver(client, [1, 0]))
    played = openhex_daemon.run(client, bridge, games=2, records=tmp_path, log=lines.append, release='r14')
    logged = [json.loads(line) for line in lines if line.startswith('{')]
    assert [row['counting_fallbacks'] for row in logged] == [1, 0]
    assert [row['counting_fallbacks_total'] for row in logged] == [1, 1]
    assert [s['stats']['counting_fallbacks'] for s in played] == [1, 0]
    for game_id, want in (('g1', 1), ('g2', 0)):
        summary = json.loads((tmp_path / game_id / 'summary.json').read_text())
        assert summary['stats']['counting_fallbacks'] == want
    assert bridge.counting_fallbacks == 1 and client.left == ['4p']


def test_interrupted_summary_records_its_own_game_delta(tmp_path, monkeypatch):
    client, bridge = Client(games=3), _counted_bridge()
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', _driver(client, [1, 0, 2], interrupt_at=2))
    with pytest.raises(KeyboardInterrupt):
        openhex_daemon.run(client, bridge, games=3, records=tmp_path, log=lambda *_: None, release='r14')
    stats = [json.loads((tmp_path / g / 'summary.json').read_text())['stats'] for g in ('g1', 'g2', 'g3')]
    assert [s['counting_fallbacks'] for s in stats] == [1, 0, 2]
    assert [s['counting_fallbacks_total'] for s in stats] == [1, 1, 3]
    assert stats[2]['end_reason'] == 'interrupted' and stats[2]['healthy'] is False
    assert client.left == ['4p']


def test_snapshot_bridge_has_no_counting_fallbacks(tmp_path, monkeypatch):
    from tools.openhex.decide import Bridge

    class Driver:
        def __init__(self, *a, **k):
            self.stats = dict(STATS)

        def run(self):
            client.ids.pop(0)
            return dict(STATS)
    client = Client(games=1)
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', Driver)
    played = openhex_daemon.run(client, Bridge('planner_hybrid_158k'), games=1, records=tmp_path,
                                log=lambda *_: None, release='r13')
    assert played[0]['stats']['counting_fallbacks'] is None
    assert played[0]['stats']['counting_fallbacks_total'] is None
