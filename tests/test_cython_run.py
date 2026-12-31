"""scripts/cython_run.py environment handling (Codex HOLD @f8f8849)."""
import os
import subprocess
from types import SimpleNamespace

import pytest

from scripts import cython_run as cr


class Calls(list):
    fail = frozenset()


@pytest.fixture
def calls(monkeypatch):
    seen = Calls()

    def fake_run(cmd, cwd=None, env=None, capture_output=False, text=False):
        seen.append((list(cmd), dict(env or {})))
        fail = seen.fail
        name = 'bind' if 'bind_cython_checkpoint.py' in ' '.join(cmd) else ('probe' if '-c' in cmd else 'command')
        return SimpleNamespace(returncode=1 if name in fail else 0, stdout='', stderr='')
    monkeypatch.setattr(cr, '_ensure_native_build', lambda env: None)
    monkeypatch.setattr(subprocess, 'run', fake_run)
    return seen


def test_explicit_model_is_kept_for_the_command_but_not_the_bind(calls, monkeypatch):
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', '/x/candidate.json')
    assert cr.main(['--', 'python', 'eval.py']) == 0
    bind = next(env for cmd, env in calls if 'bind_cython_checkpoint.py' in ' '.join(cmd))
    command = next(env for cmd, env in calls if cmd == ['python', 'eval.py'])
    assert 'CATAN_PARAMETER_MODEL' not in bind
    assert command['CATAN_PARAMETER_MODEL'] == '/x/candidate.json' and command['CATAN_ENGINE'] == 'cython'


def test_explicit_model_that_does_not_load_is_refused(calls, monkeypatch):
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', '/x/python-bound.json')
    calls.fail = {'probe'}
    with pytest.raises(SystemExit, match='does not load under Cython'):
        cr.main(['--', 'python', 'eval.py'])
    assert not any(cmd == ['python', 'eval.py'] for cmd, _ in calls)


def test_bind_failure_prevents_the_command(calls, monkeypatch):
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    calls.fail = {'bind'}
    with pytest.raises(SystemExit, match='not bound'):
        cr.main(['--', 'python', 'eval.py'])
    assert not any(cmd == ['python', 'eval.py'] for cmd, _ in calls)


def test_no_explicit_model_runs_with_selection_left_to_make_policy(calls, monkeypatch):
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    assert cr.main(['--', 'python', 'eval.py']) == 0
    command = next(env for cmd, env in calls if cmd == ['python', 'eval.py'])
    assert 'CATAN_PARAMETER_MODEL' not in command



@pytest.mark.parametrize('acceleration', ['0', '1'])
def test_engine_ready_requires_current_tiles_binary(tmp_path, monkeypatch, acceleration):
    package = tmp_path / 'catan_ai'
    package.mkdir()
    (package / '__init__.py').touch()
    (package / 'engine.py').write_text("BACKEND = 'cython'\n")
    tiles = package / 'tiles_value.py'
    tiles.write_text(
        "def native_accel_requested(): raise AssertionError('Tiles must be checked first')\n"
        "def _verify_native_accel(): raise RuntimeError('missing tiles accelerator provenance')\n"
    )
    monkeypatch.setattr(cr, 'ROOT', tmp_path)
    env = dict(os.environ, CATAN_ENGINE='cython', CATAN_TILES_ACCEL=acceleration, PYTHONPATH=str(tmp_path))
    assert not cr.engine_ready(env)

    tiles.write_text(
        "import os\n"
        "class Tiles: HAS_ACCELERATE = False\n"
        "def native_accel_requested(): return os.environ['CATAN_TILES_ACCEL'] == '1'\n"
        "def _verify_native_accel(): return Tiles()\n"
    )
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts/tiles_value_v3.py').write_text(
        "from catan_ai.tiles_value import _verify_native_accel as verify_native_accel_v3\n")
    assert cr.engine_ready(env) == (acceleration == '0')



@pytest.mark.parametrize('core_ready', [True, False])
def test_rebuild_only_tiles_when_engine_and_scoring_are_current(tmp_path, monkeypatch, core_ready):
    monkeypatch.setattr(cr, 'ROOT', tmp_path)
    readiness = iter((False, True))
    monkeypatch.setattr(cr, 'engine_ready', lambda env: next(readiness))
    monkeypatch.setattr(cr, '_native_probe', lambda env, code: core_ready)
    commands = []

    def build(command, **kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(cr.subprocess, 'run', build)
    cr._ensure_native_build({})
    assert len(commands) == 1
    assert ('--tiles-only' in commands[0]) == core_ready
