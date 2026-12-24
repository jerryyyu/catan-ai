import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/wait_done.py'
sys.path.insert(0, str(SCRIPT.parent))
import wait_done  # noqa: E402


@pytest.fixture
def job():
    jobs = []

    def start(shell):
        jobs.append(subprocess.Popen(['sh', '-c', shell]))
        return jobs[-1].pid
    yield start
    for process in jobs:
        process.kill()
        process.wait()


def wait(pid=None, log=None, line=None, minutes=0.15):
    return wait_done.wait(pid, log and str(log), line, minutes, poll=0.05, every=0.2)


def test_a_process_that_ends_with_or_without_its_end_line(job, tmp_path, capsys):
    log = tmp_path / 'log'
    log.write_text('2026-12-22 10:00:00 ET ALL DONE rc=0\nstarting again\n')       # an earlier run in the same log
    pid = job(f'sleep 0.6; echo "2026-12-23 10:00:00 ET ALL DONE rc=3" >> {log}')
    assert wait(pid, log, 'ALL DONE') == (0, 'DONE after 0 min: 2026-12-23 10:00:00 ET ALL DONE rc=3')
    assert capsys.readouterr().out.count(f'waiting for process {pid} and "ALL DONE"') >= 2
    code, text = wait(job('sleep 0.3'), log, 'QUEUE DONE')
    assert code == 1 and 'without a new "QUEUE DONE"' in text and text.endswith('ALL DONE rc=3')
    assert wait(job('sleep 0.3'))[0] == 0


def test_an_old_end_line_does_not_end_the_wait_for_a_running_job(job, tmp_path):
    log = tmp_path / 'log'
    log.write_text('ALL DONE\n')                                                    # last, but the job runs
    assert wait(job('sleep 30'), log, 'ALL DONE', 0.01)[0] == 124
    assert wait(job('sleep 0.3'), log, 'ALL DONE')[0] == 1                          # died before it wrote anything
    assert wait(None, log, 'ALL DONE')[0] == 0                                      # nothing runs: it is the end
    log.write_text('+ echo ALL DONE\n')                                             # a printed command is not the line
    assert wait(None, log, 'ALL DONE', 0.01)[0] == 124
    assert wait(None, tmp_path / 'absent', 'ALL DONE', 0.01)[0] == 124


def test_a_finished_a_wrong_and_a_reused_process_number(tmp_path, job, monkeypatch):
    gone = subprocess.Popen(['true'])
    gone.wait()
    log = tmp_path / 'log'
    log.write_text('ALL DONE\n')
    assert wait(gone.pid)[0] == 2 and wait(gone.pid, log, 'ALL DONE')[0] == 0
    times = iter(['Mon 1', 'Mon 1', 'Tue 2'])
    monkeypatch.setattr(wait_done, 'started', lambda pid: next(times))
    assert wait(4242)[0] == 0


def test_logs_without_a_last_newline_without_a_zone_and_replaced(job, tmp_path):
    log = tmp_path / 'log'
    log.write_text('ALL DONE')                                                      # no newline, and nothing new
    assert wait(job('sleep 0.3'), log, 'ALL DONE')[0] == 1
    assert wait(job(f'sleep 0.3; echo >> {log}; echo cleanup >> {log}'), log, 'ALL DONE')[0] == 1
    log.write_text('ALL DONE')
    assert wait(job(f'sleep 0.3; echo " starting again" >> {log}'), log, 'ALL DONE')[0] == 1
    log.write_text('')
    assert wait(job(f'sleep 0.3; echo 2026-12-23 20:00:00 ALL DONE rc=0 >> {log}'), log, 'ALL DONE')[0] == 0
    log.write_text('old log here\n')                                                # replaced by a longer one
    assert wait(job(f'sleep 0.3; printf "new\\nALL DONE\\ncleanup\\n" > {log}'), log, 'ALL DONE')[0] == 0


@pytest.mark.parametrize('line, end', [
    ('ALL DONE', True), ('ALL DONE rc=0', True), ('2026-12-23 20:00:00 ALL DONE', True), ('2026-12-23 20:00:00 ET ALL DONE', True),
    ('[2026-12-23 20:00:00 EST] ALL DONE', True), ('[2026-12-23T20:00:00.5+00:00] ALL DONE', True),
    ('2026-12-23 20:00:00 NOT ALL DONE', False), ('NOT ALL DONE', False), ('ALL DONEstarting', False),
    ('ALL 2026-12-23 20:00:00 DONE', False), ('2026-12-23 20:00:00x ALL DONE', False), ('+ echo ALL DONE', False)])
def test_what_counts_as_the_end_line(line, end):
    assert wait_done.is_end(line, 'ALL DONE') is end


def test_an_end_line_after_the_time_limit_is_too_late(tmp_path, monkeypatch):
    log, now = tmp_path / 'log', [0.0]

    def sleep(seconds):
        assert seconds <= 60 - now[0]
        now[0] += seconds + 0.1
        log.write_text('ALL DONE\n')
    monkeypatch.setattr(wait_done.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(wait_done.time, 'sleep', sleep)
    assert wait_done.wait(None, str(log), 'ALL DONE', 1, poll=500)[0] == 124


def test_waiting_for_itself_or_for_half_a_question_is_refused():
    for args in (['--pid', str(os.getpid())], ['--log', 'x'], [], ['--pid', '1', '--minutes', 'nan']):
        assert subprocess.run([sys.executable, SCRIPT, *args], capture_output=True).returncode == 2
