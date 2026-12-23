"""Each test is a mistake Codex held on 2026-12-22; ``[ -s out ] || cmd`` lets every one of them through."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_step.py'


@pytest.fixture
def repo(tmp_path):
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'scripts/x.py').write_text('1\n')
    (tmp_path / 'in').write_text('a')
    git(tmp_path, 'init', '-q')
    commit(tmp_path)
    return tmp_path


def git(cwd, *args):
    return subprocess.check_output(['git', '-c', 'user.email=t@example.org', '-c', 'user.name=T', *args], cwd=cwd, text=True)


def commit(cwd):
    git(cwd, 'add', 'scripts')
    git(cwd, 'commit', '-qm', 'c')


def step(repo, shell='cat in > out; echo ran >> count', *options):
    return subprocess.run([sys.executable, SCRIPT, '--in', 'in', '--out', 'out', *options, '--', 'sh', '-c', shell],
                          cwd=repo, capture_output=True, text=True)


def ran(repo):
    return len((repo / 'count').read_text().split()) if (repo / 'count').exists() else 0


def test_a_finished_step_is_reused_only_while_nothing_differs(repo):
    assert step(repo).returncode == 0 and step(repo).returncode == 0 and ran(repo) == 1
    (repo / 'in').write_text('b')                                     # same name, other content
    assert step(repo).returncode == 2 and 'different inputs' in step(repo).stderr
    (repo / 'in').write_text('a')
    assert step(repo, 'cat in > out; echo ran >> count; :').returncode == 2      # other settings
    (repo / 'out').write_text('edited')
    assert 'an output changed' in step(repo).stderr and ran(repo) == 1


def test_changed_code_is_refused_unless_the_earlier_commit_is_named(repo):
    first = git(repo, 'rev-parse', 'HEAD').strip()
    assert step(repo).returncode == 0
    (repo / 'scripts/x.py').write_text('2\n')
    assert 'uncommitted' in step(repo).stderr
    commit(repo)
    assert 'different code' in step(repo).stderr
    assert step(repo, 'cat in > out; echo ran >> count', '--made-at', first).returncode == 0 and ran(repo) == 1


def test_an_unfinished_step_never_crosses_a_code_change(repo):
    first = git(repo, 'rev-parse', 'HEAD').strip()
    shell = 'cat scripts/x.py >> out; grep -q 2 scripts/x.py'
    assert step(repo, shell).returncode == 1
    (repo / 'scripts/x.py').write_text('2\n')
    commit(repo)
    again = step(repo, shell, '--made-at', first, '--resume')
    assert again.returncode == 2 and 'different code' in again.stderr and (repo / 'out').read_text() == '1\n'


def test_an_output_of_an_unfinished_step_stays_its_own(repo):
    def run(name, command, *flags):
        return subprocess.run([sys.executable, SCRIPT, *flags, '--out', name, 'shared', '--', 'sh', '-c', command],
                              cwd=repo).returncode
    a = 'test -e ready || exit 1; echo a > a; echo a > shared'
    assert run('a', a) == 1
    assert run('b', 'echo b > b; echo b > shared') == 2 and not (repo / 'shared').exists()
    (repo / 'ready').touch()
    assert run('a', a, '--resume') == 0 and (repo / 'shared').read_text() == 'a\n'


@pytest.mark.parametrize('change', ['echo 3 > scripts/x.py', 'echo 3 > scripts/new.py',
                                    'echo 3 > scripts/x.py; git -c user.email=t@example.org -c user.name=T commit -qam c'])
def test_code_that_changes_during_the_run_is_refused(repo, change):
    assert step(repo, f'cat in > out; {change}').returncode == 2
    assert 'done' not in json.loads((repo / 'out.step.json').read_text())


def test_a_step_refused_before_it_starts_reserves_nothing(repo):
    assert step(repo, 'true', '--out', 'shared', '--pin', 'in=typo').returncode == 2
    other = [sys.executable, SCRIPT, '--out', 'b', 'shared', '--', 'sh', '-c', 'echo b > b; echo b > shared']
    assert subprocess.run(other, cwd=repo).returncode == 0


def test_a_folder_is_refused_as_an_output(repo):
    (repo / 'folder').mkdir()
    assert 'folder' in step(repo, 'true', '--out', 'folder').stderr
    assert 'folder' in step(repo, 'cat in > out; mkdir made; cp in made', '--out', 'made').stderr


def test_a_file_from_elsewhere_or_a_wrong_pin_is_refused(repo):
    assert step(repo, 'cat in > out', '--pin', 'in=' + '0' * 64).returncode == 2 and not (repo / 'out').exists()
    (repo / 'out').write_text('copied by hand')
    assert 'exists without' in step(repo).stderr and (repo / 'out').read_text() == 'copied by hand'
    (repo / 'out').unlink()
    assert step(repo, 'cat in > out', '--pin', 'in=' + hashlib.sha256(b'a').hexdigest()).returncode == 0


def test_a_failed_or_empty_step_is_never_finished_and_can_run_again(repo):
    assert step(repo, 'echo half > out; test -e fixed').returncode == 1
    assert 'done' not in json.loads((repo / 'out.step.json').read_text())
    (repo / 'in').write_text('b')
    assert step(repo, 'echo half > out; test -e fixed').returncode == 2         # resume with changed inputs
    (repo / 'in').write_text('a')
    (repo / 'fixed').touch()
    assert 'unfinished' in step(repo, 'echo half > out; test -e fixed').stderr
    assert step(repo, 'echo half > out; test -e fixed', '--resume').returncode == 0
    empty = [sys.executable, SCRIPT, '--out', 'none', '--', 'sh', '-c', ': > none']
    assert subprocess.run(empty, cwd=repo, capture_output=True).returncode == 2


def test_an_input_that_changes_during_the_run_is_refused(repo):
    assert 'changed while' in step(repo, 'cat in > out; echo b > in').stderr


def test_two_starts_cannot_both_run(repo):
    first = subprocess.Popen([sys.executable, SCRIPT, '--in', 'in', '--out', 'out', '--', 'sh', '-c',
                              'touch up; sleep 3; echo ok > out'], cwd=repo)
    while not (repo / 'up').exists():
        time.sleep(0.02)
    assert 'already running' in step(repo).stderr
    first.kill()                                                       # the job itself still runs, so still locked
    first.wait()
    assert 'already running' in step(repo).stderr


def test_a_second_output_is_locked_too_whatever_the_order_or_spelling(repo):
    first = subprocess.Popen([sys.executable, SCRIPT, '--out', 'a', 'shared', '--', 'sh', '-c',
                              'echo a > a; while [ ! -e go ]; do sleep 0.05; done; echo a > shared'], cwd=repo)
    try:
        while not (repo / 'a').exists():
            time.sleep(0.02)
        (repo / 'link').symlink_to(repo)
        for outs in (['b', 'shared'], ['link/shared', 'b']):
            second = subprocess.run([sys.executable, SCRIPT, '--out', *outs, '--', 'sh', '-c', 'echo b > b; echo b > shared'],
                                    cwd=repo, capture_output=True, text=True)
            assert second.returncode == 2 and 'already running' in second.stderr
    finally:
        (repo / 'go').touch()
        first.wait()
    assert first.returncode == 0 and (repo / 'shared').read_text() == 'a\n' and not (repo / 'b').exists()
