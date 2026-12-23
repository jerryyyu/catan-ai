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
