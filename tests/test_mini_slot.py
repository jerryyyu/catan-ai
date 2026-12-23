import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/mini_slot.py'
sys.path.insert(0, str(SCRIPT.parent))
import mini_slot  # noqa: E402
from mini_slot import SLOTS  # noqa: E402


@pytest.fixture
def start(tmp_path):
    jobs = []
    env = {k: v for k, v in os.environ.items() if k != 'MINI_SLOT_HELD'} | {'MINI_SLOTS_DIR': str(tmp_path / 'slots')}

    def run(name, n=1, shell='sleep 30'):
        jobs.append(subprocess.Popen([sys.executable, SCRIPT, '-n', str(n), '--', 'sh', '-c', f'touch {name}; exec {shell}'],
                                     cwd=tmp_path, env=env))
        return jobs[-1]
    run.env = env
    yield run
    for job in jobs:
        job.kill()
        job.wait()


def appears(path, seconds=8.0):
    end = time.time() + seconds
    while not path.exists() and time.time() < end:
        time.sleep(0.05)
    return path.exists()


def test_a_full_machine_makes_the_next_job_wait_and_a_killed_job_frees_its_slots(start, tmp_path):
    big = start('big', SLOTS - 1)
    assert appears(tmp_path / 'big')
    start('small')
    assert appears(tmp_path / 'small')
    start('late', 2)
    assert not appears(tmp_path / 'late', 2.5)
    shown = subprocess.run([sys.executable, SCRIPT, '--status'], env=start.env, capture_output=True, text=True).stdout
    assert shown.count('busy') == SLOTS and 'touch big' in shown
    big.send_signal(signal.SIGKILL)
    assert appears(tmp_path / 'late')
    waits = [json.loads(line)['waited_s'] for line in (tmp_path / 'slots/log.jsonl').read_text().splitlines()]
    assert len(waits) == 3 and waits[2] >= 2


def test_a_killed_waiter_does_not_block_the_queue(start, tmp_path):
    big = start('big', SLOTS)
    assert appears(tmp_path / 'big')
    waiter = start('waiter', SLOTS)
    time.sleep(1)
    waiter.kill()
    start('next')
    big.kill()
    assert appears(tmp_path / 'next') and not (tmp_path / 'waiter').exists()


def test_the_job_keeps_its_exit_code_runs_nicely_and_may_nest(start, tmp_path):
    inner = f'{sys.executable} {SCRIPT} -n {SLOTS} -- sh -c "ps -o ni= -p $$ > nice; echo $OMP_NUM_THREADS $NUMEXPR_NUM_THREADS > threads; exit 7"'
    start.env.update(OMP_NUM_THREADS='8', NUMEXPR_NUM_THREADS='8')
    assert start('outer', SLOTS, inner).wait(timeout=20) == 7
    assert int((tmp_path / 'nice').read_text()) >= 15
    assert (tmp_path / 'threads').read_text().strip() == '1 1'


def test_too_many_workers_are_refused(start):
    assert start('huge', SLOTS + 1).wait(timeout=20) == 2


def test_a_nested_job_cannot_take_more_than_its_parent_holds(start, tmp_path):
    assert start('outer', 1, f'{sys.executable} {SCRIPT} -n 2 -- touch inner').wait(timeout=20) == 2
    assert not (tmp_path / 'inner').exists()


def slot(start, tmp_path, *args):
    return subprocess.run([sys.executable, SCRIPT, *args], cwd=tmp_path, env=start.env, capture_output=True, text=True, timeout=20)


def test_an_urgent_job_skips_a_full_queue_and_is_logged_and_shown(start, tmp_path):
    start('big', SLOTS)
    assert appears(tmp_path / 'big')
    start.env['OMP_NUM_THREADS'] = '8'
    script = f'echo $OMP_NUM_THREADS > threads; {sys.executable} {SCRIPT} --status'
    done = slot(start, tmp_path, '--urgent', 'release build', '--', 'sh', '-c', script)
    assert done.returncode == 0 and 'urgent: release build (pid' in done.stdout and 'load over' in done.stdout
    assert (tmp_path / 'threads').read_text().strip() == '8'
    last = json.loads((tmp_path / 'slots/log.jsonl').read_text().splitlines()[-1])
    assert last['urgent'] == 'release build' and last['n'] == 0 and last['waited_s'] <= 5
    assert 'urgent: none' in slot(start, tmp_path, '--status').stdout
    for wrong in (['--urgent', ' '], ['--urgent', 'x', '-n', '2'], ['--urgent', 'x', '--quiet'], ['--quiet', '--wait', 'nan']):
        assert slot(start, tmp_path, *wrong, '--', 'true').returncode == 2


def test_a_machine_that_never_gets_quiet_is_reported_and_nothing_runs(start, tmp_path):
    loaded = slot(start, tmp_path, '--quiet', '--max-load', '0', '--wait', '0.02', '--', 'touch', 'timing')
    assert loaded.returncode == 75 and 'NOT QUIET' in loaded.stderr and 'limit 0' in loaded.stderr
    start('small')
    assert appears(tmp_path / 'small')                                 # the failed wait gave its slots back
    busy = slot(start, tmp_path, '--quiet', '--max-load', '9999', '--wait', '0.02', '--', 'touch', 'timing')
    assert busy.returncode == 75 and 'hold slots' in busy.stderr and not (tmp_path / 'timing').exists()
    assert [json.loads(x)['ran'] for x in (tmp_path / 'slots/log.jsonl').read_text().splitlines()] == [False, True, False]


@pytest.mark.parametrize('loads, urgent, quiet_at', [
    ([3], False, 60),                       # a full minute below the limit
    ([3] * 11 + [4] + [3], False, 120),     # one reading at the limit starts the minute again
    ([4], False, None),
    ([3], True, None),
])
def test_quiet_means_a_full_minute_without_load_or_urgent_jobs(tmp_path, monkeypatch, loads, urgent, quiet_at):
    now = [0.0]
    monkeypatch.setattr(mini_slot, 'FOLDER', tmp_path)
    monkeypatch.setattr(mini_slot.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(mini_slot.time, 'sleep', lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(mini_slot.os, 'getloadavg', lambda: (loads[min(int(now[0] / 5), len(loads) - 1)], 0, 0))
    job = mini_slot.start_urgent('build') if urgent else None
    assert mini_slot.wait_quiet(4, 600) is (quiet_at is not None)
    assert quiet_at is None or now[0] == quiet_at
    del job


def test_a_short_urgent_job_restarts_the_minute_and_the_deadline_wins(tmp_path, monkeypatch):
    now, runs = [0.0], []

    def sleep(seconds):
        now[0] += seconds
        if now[0] == 30 and runs:
            mini_slot.start_urgent('short').close()                     # started and ended between two polls
    monkeypatch.setattr(mini_slot, 'FOLDER', tmp_path)
    monkeypatch.setattr(mini_slot.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(mini_slot.time, 'sleep', sleep)
    monkeypatch.setattr(mini_slot.os, 'getloadavg', lambda: (1, 0, 0))
    assert mini_slot.wait_quiet(4, 59) is False and now[0] == 59
    now[0] = 0
    assert mini_slot.wait_quiet(4, 60) is True
    now[0] = 0
    runs.append(1)
    assert mini_slot.wait_quiet(4, 600) is True and now[0] == 90


def test_a_quiet_run_starts_at_normal_priority_holding_every_slot(start, tmp_path, monkeypatch):
    script = "import mini_slot; mini_slot.QUIET_SECONDS = 0; mini_slot.main(['--quiet', '--max-load', '1e9', '--wait', '1', '--'," \
             " 'sh', '-c', 'ps -o ni= -p $$; " + f"{sys.executable} {SCRIPT} --status'])"
    done = subprocess.run([sys.executable, '-c', script], cwd=tmp_path, env=start.env | {'PYTHONPATH': str(SCRIPT.parent)},
                          capture_output=True, text=True, timeout=30)
    assert done.stdout.count('busy') == SLOTS and int(done.stdout.split()[0]) == os.nice(0)
