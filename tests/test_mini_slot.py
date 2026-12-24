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
from mini_slot import SHARE, SLOTS  # noqa: E402


@pytest.fixture
def start(tmp_path):
    jobs = []
    env = {k: v for k, v in os.environ.items() if k != 'MINI_SLOT_HELD'} | {'MINI_SLOTS_DIR': str(tmp_path / 'slots')}

    def run(name, n=1, shell='sleep 30', options=('--short',)):
        jobs.append(subprocess.Popen([sys.executable, SCRIPT, '-n', str(n), *options, '--', 'sh', '-c', f'touch {name}; exec {shell}'],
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
    assert done.returncode == 0 and 'urgent: release build (other pid' in done.stdout and 'load over' in done.stdout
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


CATAN, OTHER, SHORT = ('--project', 'catan'), ('--project', 'other'), ('--project', 'catan', '--short')


def test_a_project_at_its_share_leaves_the_free_slots_to_the_other_one(start, tmp_path):
    """16:20 ET on 2026-12-23: five agents of one project held all six slots with one or two each."""
    first = start('a', 2, options=CATAN)
    assert appears(tmp_path / 'a')
    start('b', 1, options=CATAN)
    assert appears(tmp_path / 'b')
    start('fourth', 1, options=CATAN)
    assert not appears(tmp_path / 'fourth', 2.5)
    start('theirs', SHARE, options=OTHER)                              # the waiting job does not hold up the queue
    assert appears(tmp_path / 'theirs')
    first.kill()
    assert appears(tmp_path / 'fourth')
    shown = slot(start, tmp_path, '--status').stdout
    assert shown.count('min, catan pid') == 2 and shown.count('min, other pid') == SHARE and 'waiting: none' in shown


def test_a_short_job_borrows_free_slots_only_while_the_other_project_does_not_wait(start, tmp_path):
    start('share', SHARE, options=CATAN)
    assert appears(tmp_path / 'share')
    start('borrowed', 1, options=SHORT)
    assert appears(tmp_path / 'borrowed')
    theirs = start('theirs', SHARE, options=OTHER)                     # two slots are free, it needs three
    time.sleep(1.5)
    assert 'waiting: other for 3' in slot(start, tmp_path, '--status').stdout
    start('late', 1, options=SHORT)
    assert not appears(tmp_path / 'late', 2.5) and not (tmp_path / 'theirs').exists()
    theirs.kill()
    assert appears(tmp_path / 'late')


def test_a_short_job_does_not_take_a_slot_while_the_other_project_is_registered(start, tmp_path):
    (tmp_path / 'slots').mkdir()
    start('share', SHARE, options=CATAN)
    assert appears(tmp_path / 'share')
    with open(tmp_path / 'slots/waiting-other-1', 'a') as asked:         # it has asked but not reached the queue yet
        mini_slot.fcntl.flock(asked, mini_slot.fcntl.LOCK_SH)
        start('borrowed', 1, options=SHORT)
        assert not appears(tmp_path / 'borrowed', 2.5)
    assert appears(tmp_path / 'borrowed')


def test_a_job_whose_share_frees_up_goes_before_a_later_short_job(start, tmp_path):
    first = start('one', 1, options=OTHER)
    start('two', SHARE - 1, options=OTHER)
    start('share', SHARE, options=CATAN)
    assert all(appears(tmp_path / name) for name in ('one', 'two', 'share'))
    start('theirs', 1, options=OTHER)
    time.sleep(1.5)                                                    # it has been told to wait for its share
    assert 'waiting: other for 1' in slot(start, tmp_path, '--status').stdout
    first.kill()
    first.wait()
    for i in range(4):                                                 # shorts arriving in its one-second pause
        start(f'short{i}', 1, options=SHORT)
    assert appears(tmp_path / 'theirs')
    assert not list(tmp_path.glob('short*'))


def test_a_waiting_job_that_is_over_its_own_share_does_not_block_a_short_one(start, tmp_path):
    start('two', 2, options=OTHER)
    start('share', SHARE, options=CATAN)
    assert appears(tmp_path / 'two') and appears(tmp_path / 'share')
    start('theirs', 2, options=OTHER)                                  # 2 + 2 is over its share, one slot is free
    time.sleep(1)
    start('short', 1, options=SHORT)
    assert appears(tmp_path / 'short')


def test_a_long_job_larger_than_the_share_is_refused(start):
    assert start('huge', SHARE + 1, options=CATAN).wait(timeout=20) == 2


def test_the_project_comes_from_the_path_or_the_git_checkout_and_old_copies_are_counted(tmp_path):
    review = tmp_path / 'r670/web'
    review.mkdir(parents=True)
    assert mini_slot.project_of(tmp_path / 'catan-ai-td/x') == 'catan' and mini_slot.project_of(review) == 'other'
    (tmp_path / 'r670/.git').write_text('gitdir: /somewhere/catan-ai/.git/worktrees/r670\n')
    assert mini_slot.project_of(review) == 'catan'
    assert mini_slot.owner('catan short pid 1 in web: x') == 'catan' and mini_slot.owner('other pid 1 in catan-x: y') == 'other'
    assert mini_slot.owner('pid 1 in catan-ai-td: x') == 'catan' and mini_slot.owner('pid 1 in web: catan') == 'other'


def test_status_names_a_short_job_that_runs_too_long(start, tmp_path):
    start('a', 1, options=SHORT)
    assert appears(tmp_path / 'a')
    assert 'OVER' not in slot(start, tmp_path, '--status').stdout
    old = time.time() - 21 * 60
    os.utime(next(p for p in (tmp_path / 'slots').glob('slot-*') if p.read_text()), (old, old))
    assert 'busy 21 min OVER ITS 20 MINUTES, catan short pid' in slot(start, tmp_path, '--status').stdout


NY = mini_slot.NEW_YORK


def at(*when):
    return mini_slot.datetime(*when, tzinfo=NY).timestamp()


@pytest.fixture
def night(tmp_path, monkeypatch):
    """23:30 on an ordinary night, in this process, with an empty machine."""
    clock = [at(2026, 12, 24, 23, 30)]
    monkeypatch.setattr(mini_slot, 'FOLDER', tmp_path)
    monkeypatch.setattr(mini_slot.time, 'time', lambda: clock[0])
    monkeypatch.setattr(mini_slot.shutil, 'disk_usage', lambda path: mini_slot.shutil._ntuple_diskusage(0, 0, int(16e9)))
    return clock


REAL_SLEEP = time.sleep


def gone(pid_file, seconds=10.0):
    """A killed process may take a moment to disappear."""
    end = time.time() + seconds
    while mini_slot.started(int(pid_file.read_text())) != '' and time.time() < end:
        time.sleep(0.05)
    return time.time() < end


class Waits(Exception):
    pass


def ask(monkeypatch, n, project='catan', **kind):
    """``take`` for a job that must not wait: raises ``Waits`` instead of sleeping."""
    def sleep(seconds, real=REAL_SLEEP):
        if seconds >= 1:   # shorter ones are Python's own, while it waits for ps
            raise Waits
        real(seconds)
    monkeypatch.setattr(mini_slot.time, 'sleep', sleep)
    return mini_slot.take(n, project, 'pid 1 in x: y', **kind)


@pytest.mark.parametrize('when, end', [
    ((2026, 12, 24, 22, 59), None), ((2026, 12, 24, 23, 0), (2026, 12, 25, 6)), ((2026, 12, 25, 5, 59), (2026, 12, 25, 6)),
    ((2026, 12, 25, 6, 0), None), ((2026, 12, 31, 23, 30), (2027, 1, 1, 6)),
    ((2027, 3, 13, 23, 0), (2027, 3, 14, 6)), ((2027, 3, 14, 3, 30), (2027, 3, 14, 6)),        # clocks go forward
    ((2027, 11, 6, 23, 0), (2027, 11, 7, 6)), ((2027, 11, 7, 1, 30), (2027, 11, 7, 6)),        # clocks go back
])
def test_the_night_ends_at_six_in_new_york(when, end):
    assert mini_slot.night_end(at(*when)) == (end and at(*end))


def test_the_nights_when_the_clocks_change_are_seven_hours_long_give_or_take_one():
    assert mini_slot.night_end(at(2027, 3, 13, 23)) - at(2027, 3, 13, 23) == 6 * 3600
    assert mini_slot.night_end(at(2027, 11, 6, 23)) - at(2027, 11, 6, 23) == 8 * 3600
    second_130 = mini_slot.datetime(2027, 11, 7, 1, 30, fold=1, tzinfo=NY).timestamp()
    assert second_130 - at(2027, 11, 7, 1, 30) == 3600 and mini_slot.night_end(second_130) == at(2027, 11, 7, 6)


def test_night_jobs_of_both_projects_together_reach_five_and_leave_one_slot(night, monkeypatch):
    first, end = ask(monkeypatch, 4, night=60)
    assert len(first) == 4 and end == night[0] + 3600
    second, end = ask(monkeypatch, 1, 'other', night=480)
    assert end == at(2026, 12, 25, 6)                                  # 06:00 comes before the eight hours
    for project in ('catan', 'other'):
        with pytest.raises(Waits):
            ask(monkeypatch, 1, project, night=60)
        with pytest.raises(Waits):
            ask(monkeypatch, 1, project)                               # an ordinary long job leaves it free too
    short, _ = ask(monkeypatch, 1, short=True)                         # over the share, but nobody who could use it waits
    assert len(short) == 1


def test_a_long_job_held_back_by_the_night_does_not_keep_a_short_one_from_the_last_slot(night, monkeypatch):
    held = ask(monkeypatch, 5, night=60)
    with open(mini_slot.FOLDER / 'waiting-other-1', 'a') as asked:
        mini_slot.fcntl.flock(asked, mini_slot.fcntl.LOCK_SH)
        assert ask(monkeypatch, 1, short=True)[0]
    del held


@pytest.mark.parametrize('name', ['waiting-other-1', 'waiting-catan-2', 'waiting-other-1-short', 'waiting-other-0'])
def test_a_night_job_waits_while_anybody_waits(night, monkeypatch, name):
    with open(mini_slot.FOLDER / name, 'a') as asked:
        mini_slot.fcntl.flock(asked, mini_slot.fcntl.LOCK_SH)
        with pytest.raises(Waits):
            ask(monkeypatch, 1, night=60)
    assert ask(monkeypatch, 1, night=60)[0]


def test_a_night_job_waits_for_night_disk_and_live_bots(night, monkeypatch, tmp_path):
    night[0] = at(2026, 12, 24, 22, 30)
    with pytest.raises(Waits):
        ask(monkeypatch, 1, night=60)
    night[0] = at(2026, 12, 24, 23, 30)
    monkeypatch.setattr(mini_slot.shutil, 'disk_usage', lambda path: mini_slot.shutil._ntuple_diskusage(0, 0, int(14e9)))
    with pytest.raises(Waits):
        ask(monkeypatch, 1, night=60)
    monkeypatch.setattr(mini_slot.shutil, 'disk_usage', lambda path: mini_slot.shutil._ntuple_diskusage(0, 0, int(16e9)))
    bot = subprocess.Popen(['sleep', '60'])
    assert mini_slot.main(['--live-bot', str(bot.pid)]) == 0
    with pytest.raises(Waits):
        ask(monkeypatch, 1, night=60)
    bot.kill()
    bot.wait()
    (tmp_path / f'bot-{os.getpid()}').write_text('Mon Jan 1 00:00:00 2001')           # a reused number is no bot
    assert ask(monkeypatch, 1, night=60)[0]


def test_a_live_bot_is_seen_from_any_time_zone_and_when_ps_fails(night, monkeypatch):
    monkeypatch.setenv('TZ', 'UTC')
    assert mini_slot.main(['--live-bot', str(os.getpid())]) == 0
    monkeypatch.setenv('TZ', 'America/New_York')
    monkeypatch.setenv('LC_ALL', 'de_DE.UTF-8')
    assert mini_slot.live_bots() == [str(os.getpid())] and mini_slot.night_plan(5)[0].startswith('live bot')
    monkeypatch.setattr(mini_slot.subprocess, 'run', lambda *a, **k: subprocess.CompletedProcess(a, 1, ''))
    assert mini_slot.night_plan(5)[0].startswith('live bot')


def test_a_night_job_that_would_overlap_a_reservation_is_refused(night, monkeypatch, capsys):
    assert mini_slot.main(['--reserve', '2026-12-25T01:00', '2026-12-25T02:00', '--project', 'other']) == 0
    with pytest.raises(mini_slot.Reserved, match='2026-12-25 01:00 to 2026-12-25 02:00'):
        ask(monkeypatch, 1, night=91)
    assert ask(monkeypatch, 1, night=90)[0]                            # it ends as the window begins
    night[0] = at(2026, 12, 25, 2)
    assert ask(monkeypatch, 1, night=90)[0]
    Path(capsys.readouterr().out.split('delete ')[1].strip()).unlink()
    assert mini_slot.reservations() == []
    for wrong in (['2026-12-24T23:00', '2026-12-25T03:00'], ['2026-12-26T03:00', '2026-12-26T02:00'], ['tomorrow', 'later']):
        with pytest.raises(SystemExit):
            mini_slot.main(['--reserve', *wrong])


def test_a_reservation_in_the_repeated_hour_covers_both_readings(night):
    night[0] = at(2027, 11, 6, 12)
    assert mini_slot.main(['--reserve', '2027-11-07T01:15', '2027-11-07T01:45']) == 0
    (first, last), = mini_slot.reservations()
    assert first == at(2027, 11, 7, 1, 15) and last - first == 5400


@pytest.fixture
def handlers():
    """``run_until`` sets signal handlers for its whole process, which here is pytest."""
    before = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGCHLD)}
    yield
    for number, handler in before.items():
        signal.signal(number, handler)


def night_process(start, tmp_path, minutes, shell):
    """The real command line at a pretended night."""
    script = ("import sys, mini_slot as m; m.night_end = lambda now: now + 3600; m.NIGHT_FREE_BYTES = 0; m.NIGHT_GRACE = 1; "
              f"m.sys.exit(m.main(['--night', '{minutes}', '-n', '5', '--project', 'catan', '--', 'sh', '-c', sys.argv[1]]))")
    return subprocess.Popen([sys.executable, '-c', script, shell], cwd=tmp_path, env=start.env | {'PYTHONPATH': str(SCRIPT.parent)},
                            stderr=subprocess.PIPE, text=True)


def test_a_night_job_from_the_command_line_shows_its_end_and_stops_when_told(start, tmp_path):
    job = night_process(start, tmp_path, 60, 'ps -o ni= -p $$ > nice; echo $$ > pid; sleep 60')
    assert appears(tmp_path / 'pid')
    shown = slot(start, tmp_path, '--status').stdout
    assert shown.count('min, catan night until 20') == 5 and 'slot 5: free' in shown
    assert int((tmp_path / 'nice').read_text()) >= 15
    job.terminate()                                                    # its own process: it passes the stop on
    assert job.wait(timeout=20) == 124 and 'STOPPED' in job.stderr.read()
    assert gone(tmp_path / 'pid')
    assert slot(start, tmp_path, '--status').stdout.count('free') == SLOTS


def test_a_command_whose_watcher_is_killed_keeps_its_slots(start, tmp_path):
    job = night_process(start, tmp_path, 2, 'echo $$ > pid; exec sleep 300')
    assert appears(tmp_path / 'pid')
    pid = int((tmp_path / 'pid').read_text())
    job.kill()
    job.wait()
    try:   # it goes on, keeps its slots, and its own alarm ends it (next test)
        assert mini_slot.started(pid) and slot(start, tmp_path, '--status').stdout.count('busy') == 5
    finally:
        os.kill(pid, signal.SIGKILL)


def test_the_backup_alarm_stops_the_command(tmp_path, handlers, monkeypatch):
    monkeypatch.setattr(mini_slot, 'NIGHT_GRACE', 0)
    monkeypatch.setattr(mini_slot, 'ended', lambda child: child.poll() is not None)     # as if nobody watched the end
    begin = time.time()
    real = mini_slot.time.time
    monkeypatch.setattr(mini_slot.time, 'time', lambda: min(real(), begin + 0.5))
    assert mini_slot.run_until(begin + 1.5, ['sleep', '60'], []) == 128 + signal.SIGALRM


def test_a_night_job_is_stopped_at_its_end_with_its_group_and_nothing_else(tmp_path, monkeypatch, handlers):
    monkeypatch.setattr(mini_slot, 'NIGHT_GRACE', 1)
    other = subprocess.Popen(['sleep', '60'])
    script = 'trap "" TERM; sh -c "echo \\$\\$ > inner; trap \\"\\" TERM; while :; do sleep 0.1; done" & while :; do sleep 0.1; done'
    monkeypatch.chdir(tmp_path)
    begin = time.time()
    assert mini_slot.run_until(begin + 3, ['sh', '-c', script], []) == 124
    assert 2.9 <= time.time() - begin < 15 and other.poll() is None
    assert gone(tmp_path / 'inner')
    other.kill()
    other.wait()


def test_a_night_job_that_ends_by_itself_keeps_its_exit_code_and_leaves_nothing(tmp_path, monkeypatch, handlers):
    monkeypatch.chdir(tmp_path)
    assert mini_slot.run_until(time.time() + 600, ['sh', '-c', 'sleep 300 & echo $! > inner; exit 7'], []) == 7
    assert gone(tmp_path / 'inner')


def test_an_ignored_child_signal_does_not_free_the_number_before_the_group_is_stopped(monkeypatch, handlers):
    sent = []
    monkeypatch.setattr(mini_slot.os, 'killpg', lambda group, number: sent.append((group, mini_slot.ps(group, 'stat='))))
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    monkeypatch.setattr(mini_slot, 'NIGHT_GRACE', 1)
    assert mini_slot.run_until(time.time() + 20, ['sh', '-c', 'exit 3'], []) == 3
    assert [state[:1] for _, state in sent] == ['Z']                   # still ours to name, not collected


def test_a_failing_ps_never_stops_a_night_job(monkeypatch):
    child = subprocess.Popen(['sleep', '60'])
    for broken in (lambda *a, **k: subprocess.CompletedProcess(a, 1, ''), lambda *a, **k: (_ for _ in ()).throw(OSError()),
                   lambda *a, **k: (_ for _ in ()).throw(subprocess.TimeoutExpired('ps', 2))):
        with monkeypatch.context() as patch:
            patch.setattr(mini_slot.subprocess, 'run', broken)
            assert mini_slot.ended(child) is False and mini_slot.started(child.pid) is None
    child.kill()
    child.wait()


def test_night_options_that_make_no_sense_are_refused(start, tmp_path):
    for wrong in (['--night', '1'], ['--night', '481'], ['--night', 'nan'], ['--night', '60', '-n', '6'],
                  ['--night', '60', '--short'], ['--night', '60', '--quiet'], ['--live-bot', '99999999']):
        assert slot(start, tmp_path, *wrong, '--', 'true').returncode == 2
