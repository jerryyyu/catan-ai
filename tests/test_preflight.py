import json
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import preflight  # noqa: E402


def test_shell_rules_catch_the_held_forms():
    held = 'set -uo pipefail\n[ -s "$W/order.json" ] || $PY order\n[[ -e checkpoints/$f ]] || cp $f checkpoints/\n'
    assert [p.split(':')[0] for p in preflight.shell_problems(held)] == ['1', '2', '3']
    fine = 'set -euo pipefail\n[ -s in ] || die "no input"\n[ -d out ] || mkdir out\n[[ -e x ]] || { echo no; exit 1; }\n'
    assert preflight.shell_problems(fine) == []


def test_a_bound_rounded_inside_a_helper_is_caught_at_the_comparison():
    held = '''
def bound(mean, se):
    return [round(float(v), 6) for v in (mean, mean + 2.3263 * se)]
def check(rows):
    kept = {k: bound(*v) for k, v in rows.items()}
    return all(v[1] <= 0.0003 for v in kept.values())
'''
    assert [p.split(':')[0] for p in preflight.rounding_problems(held)] == ['6']
    assert preflight.rounding_problems(held.replace('round(float(v), 6)', 'float(v)')) == []
    shown = 'def show(x):\n    ok = x <= 0.5\n    return {"x": round(x, 2), "pass": ok}\n'
    assert preflight.rounding_problems(shown) == []


def test_a_changed_declaration_selects_the_tests_that_read_every_declaration():
    tests = {'tests/test_a.py': "(ROOT / 'experiments').glob('*.json')", 'tests/test_b.py': 'import td_actions',
             'tests/test_c.py': 'nothing'}
    assert preflight.tests_for(['experiments/new-gs.json'], tests) == ['tests/test_a.py']
    assert preflight.tests_for(['scripts/td_actions.py', 'tests/test_c.py'], tests) == ['tests/test_b.py', 'tests/test_c.py']


def test_a_changed_declaration_is_checked_against_fresh_remote_branches(tmp_path, monkeypatch):
    """#670 lost a round because its seeds were already reserved on another open branch."""
    def run(cwd, *args):
        return subprocess.check_output(['git', '-c', 'user.email=t@example.org', '-c', 'user.name=T', *args], cwd=cwd, text=True)

    def declare(repo, name, first):
        (repo / 'experiments').mkdir(exist_ok=True)
        (repo / f'experiments/{name}.json').write_text(json.dumps({'kind': 'openhex-arena', 'seeds': [first, 10]}))
        run(repo, 'add', '.')
        run(repo, 'commit', '-qm', name)
        run(repo, 'push', '-q', 'origin', f'HEAD:{name}')
    run(tmp_path, 'init', '-q', '--bare', 'origin.git')
    for name in ('mine', 'peer'):
        run(tmp_path, 'clone', '-q', 'origin.git', name)
    monkeypatch.setattr(preflight, 'ROOT', tmp_path / 'mine')
    monkeypatch.chdir(tmp_path / 'mine')
    declare(tmp_path / 'mine', 'ours', 33_300_000)
    assert preflight.seed_problems(['experiments/ours.json', 'scripts/x.py']) == []
    declare(tmp_path / 'peer', 'theirs', 33_300_030)                   # inside our block only once widened to 4 seats
    assert 'overlap 33300030-' in preflight.seed_problems(['experiments/ours.json'])[0]
    assert preflight.seed_problems(['scripts/x.py', 'experiments/deleted.json']) == []
    ours = tmp_path / 'mine/experiments/ours.json'
    ours.write_text(json.dumps({'kind': 'openhex-arena', 'seeds': [33_300_000, 10], 'seed_reuse': None}))
    assert 'overlap' in preflight.seed_problems(['experiments/ours.json'])[0]             # not a valid replay marker
    ours.write_text(json.dumps({'kind': 'openhex-arena', 'seeds': [999_999, 100]}))
    assert 'no seed block' in preflight.seed_problems(['experiments/ours.json'])[0]


def test_only_tests_close_to_the_change_need_local_weights():
    tests = ['tests/test_lookahead.py', 'tests/test_lookahead_r23.py', 'tests/test_release_seat.py', 'tests/test_x.py']
    assert preflight.close_to(['scripts/lookahead.py', 'native/release.h', 'tests/test_x.py'], tests) == [tests[0], tests[1], tests[3]]


def test_a_test_named_after_a_changed_file_is_selected_even_if_it_never_mentions_it():
    tests = {'tests/test_vpto_perf_tiles.py': 'byte parity', 'tests/test_other.py': ''}
    assert preflight.tests_for(['scripts/vpto_perf_tiles.py'], tests) == ['tests/test_vpto_perf_tiles.py']


@pytest.mark.parametrize('kernel', ['src/catan_ai/_tiles_accel.c', 'scripts/_tiles_accel_v3.c'])
def test_a_kernel_changed_alone_runs_its_parity_tests_natively(monkeypatch, kernel):
    ran = []
    monkeypatch.setattr(preflight, 'git', lambda *a: kernel if a[0] == 'diff' else '' if a[0] == 'status' else 'x')
    monkeypatch.setattr(preflight, 'native_command', lambda: ['NATIVE'])
    monkeypatch.setattr(preflight.subprocess, 'run', lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.setenv('MINI_SLOT_HELD', '1')
    assert preflight.main(['--no-smoke', 'x', '--all']) == 0
    assert ran[-1][0] == 'NATIVE'
    assert any(Path(kernel).stem in (preflight.ROOT / a).read_text() for a in ran[-1] if a.startswith('tests/'))


def test_shared_code_that_no_test_mentions_is_refused(monkeypatch, capsys):
    orphan = 'src/catan_ai/nobody_' + 'tests_this.py'                  # split, or this file would mention it
    changed = f'src/catan_ai/_tiles_accel.c\n{orphan}'
    monkeypatch.setattr(preflight, 'git', lambda *a: changed if a[0] == 'diff' else '' if a[0] == 'status' else 'x')
    monkeypatch.setattr(preflight, 'native_command', lambda: ['NATIVE'])
    monkeypatch.setattr(preflight.Path, 'exists', lambda self: True)
    monkeypatch.setattr(preflight, 'file_problems', lambda path: [])
    monkeypatch.setattr(preflight.subprocess, 'run', lambda *a, **k: pytest.fail('ran something'))
    assert preflight.main(['--no-smoke', 'x', '--all']) == 1
    assert f'no test mentions {orphan}' in capsys.readouterr().out


@pytest.mark.parametrize('args, native, reason', [([], ['NATIVE'], 'run with --all'), (['--all'], [], 'needs the native engine')])
def test_shared_code_needs_all_tests_on_a_confirmed_native_engine(monkeypatch, capsys, args, native, reason):
    monkeypatch.setattr(preflight, 'git', lambda *a: 'src/catan_ai/engine.py' if a[0] == 'diff' else '' if a[0] == 'status' else 'x')
    monkeypatch.setattr(preflight, 'native_command', lambda: native)
    monkeypatch.setattr(preflight.subprocess, 'run', lambda *a, **k: pytest.fail('ran something'))
    assert preflight.main(['--no-smoke', 'x', *args]) == 1 and reason in capsys.readouterr().out


@pytest.mark.parametrize('installed', [True, False])
def test_the_queue_uses_the_installed_copy_not_the_one_in_the_checkout(monkeypatch, tmp_path, capsys, installed):
    ran = []
    copy = tmp_path / 'mini_slot.py'
    if installed:
        copy.touch()
    monkeypatch.setattr(preflight, 'MINI_SLOT', copy)
    monkeypatch.setattr(preflight, 'git', lambda *a: '' if a[0] in ('diff', 'status') else 'x')
    monkeypatch.setattr(preflight.subprocess, 'run', lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.delenv('MINI_SLOT_HELD', raising=False)
    assert preflight.main(['--no-smoke', 'x']) == 0
    assert ran[-1][1] == str(copy if installed else preflight.ROOT / 'scripts/mini_slot.py')
    assert ('not installed' in capsys.readouterr().out) is not installed


def test_heavy_steps_queue_once_and_run_on_the_right_engine(monkeypatch, capfd):
    ran = []
    monkeypatch.setattr(preflight, 'git', lambda *a: 'tests/test_preflight.py\nscripts/mini_slot.py' if a[0] == 'diff'
                        else '' if a[0] == 'status' else 'x')
    monkeypatch.setattr(preflight, 'native_command', lambda: ['NATIVE'])
    monkeypatch.setattr(preflight.subprocess, 'run', lambda cmd, **k: ran.append(cmd) or subprocess.CompletedProcess(cmd, 0))
    monkeypatch.delenv('MINI_SLOT_HELD', raising=False)
    assert preflight.main(['--smoke', 'true', '--slots', '3']) == 0
    assert ran[-1][1].endswith('mini_slot.py') and ran[-1][-4:] == ['--smoke', 'true', '--slots', '3'] and len(ran) == 2
    ran.clear()
    monkeypatch.setenv('MINI_SLOT_HELD', '3')
    assert preflight.main(['--smoke', 'true', '--slots', '3']) == 0
    _, plain, native, smoke = ran
    files = [[a for a in step if a.startswith('tests/')] for step in (plain, native)]
    assert 'CATAN_ENGINE=python uv run' in plain[2] and set(files[0]) >= set(files[1])
    assert native[0] == 'NATIVE' and files[1] == ['tests/test_mini_slot.py', 'tests/test_preflight.py']
    assert '--maxfail=3' in plain and '--maxfail=3' in native and smoke[-1] == 'true'
    assert 'preflight took' in capfd.readouterr().out


def test_the_native_engine_needs_local_weights_and_a_build(tmp_path, monkeypatch):
    (tmp_path / 'checkpoints').mkdir()
    monkeypatch.setattr(preflight, 'ROOT', tmp_path)
    assert preflight.native_command() == []
    (tmp_path / 'checkpoints/x.npz').touch()
    monkeypatch.setattr(preflight.importlib.util, 'find_spec', lambda name: None)
    monkeypatch.setattr(preflight.cython_run, 'engine_ready', lambda env: env['CATAN_ENGINE'] == 'cython')
    assert preflight.native_command()[-2:] == ['scripts/cython_run.py', '--']
    monkeypatch.setattr(preflight.cython_run, 'engine_ready', lambda env: False)
    assert preflight.native_command() == []
