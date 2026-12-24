#!/usr/bin/env python3
"""Run a job on the shared Mini only when a slot is free, at low priority. Standard library only.

    python3 scripts/mini_slot.py [-n WORKERS] -- CMD ARGS...     # one slot per busy process the job starts
    python3 scripts/mini_slot.py --urgent 'release build' -- CMD ARGS...   # skips the queue, at normal priority
    python3 scripts/mini_slot.py --quiet [--max-load 4] [--wait 20] -- CMD ARGS...   # a timing run on a quiet machine
    python3 scripts/mini_slot.py --night MINUTES [-n WORKERS] -- CMD ARGS...   # long, 23:00 to 06:00 New York time
    python3 scripts/mini_slot.py --reserve 2026-12-25T01:00 2026-12-25T02:30   # no night job overlaps this window
    python3 scripts/mini_slot.py --live-bot PID      # no night job starts while this process, a live bot, runs
    python3 scripts/mini_slot.py --status

It waits its turn, then becomes the job (exec), so signals, output and the exit code are the job's own. A slot is a
kernel file lock: it is freed when the job ends, however it ends. It never signals another process,
except the command of a ``--night`` job it started itself.
Math libraries are held to one thread per process. Jobs start in the order they asked, within their project's share. Every start adds a line to ~/.cache/mini-slots/log.jsonl with how long it waited.

A project holds at most 3 slots, so a job that would make it 4 waits. The exception is ``--short``, for a job that ends
within 20 minutes: it may use slots that are free right now while no job of the other project waits for one. The project
is catan if the folder's path or its Git remote says so, else other; ``--project`` names it. The 20 minutes are the
caller's word: ``--status`` shows who is over, and nothing is stopped.

``--urgent`` takes no slot. Its reason is in the log, and in ``--status`` while it runs.
``--quiet`` takes every slot, then needs no urgent job and a load under ``--max-load`` for a full minute. If that does
not happen within ``--wait`` minutes it says so and exits 75 without running CMD. It cannot hold back work that uses no
slot, and an urgent job may still start during the run: the log shows it. Both leave the thread settings alone.

``--night`` lifts the share of 3: with it the busy slots of both projects together may reach 5, and one stays free. THE JOB
IS STOPPED after MINUTES or at 06:00, whichever comes first, so it must be able to resume or be safe to lose. Its process
group gets SIGTERM 30 seconds before that end and SIGKILL at the end; a program that leaves the group is not stopped.
It waits until it is night, nobody else waits, 15 GB of disk are free and no marked bot runs. If it would overlap a
reservation it exits 75 without running. While a night job runs, other long jobs also leave one slot free.
``--reserve`` takes New York time and prints the file to delete to cancel it. Night jobs already running are not stopped.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

SLOTS = 6   # for the whole machine, shared by every project (docs/PROCESS_LOG.md, 2026-12-23)
SHARE = 3   # slots one project may hold, agreed with Sheng Ji 2026-12-23
SHORT_MINUTES = 20
PROJECTS = ('catan', 'other')
NIGHT_SLOTS = 5   # busy slots with a night job among them, both projects together, agreed 2026-12-24
NIGHT_FREE_BYTES = 15e9
NIGHT_GRACE = 30   # seconds from SIGTERM to SIGKILL
NEW_YORK = ZoneInfo('America/New_York')
NICE = 15
QUIET_SECONDS = 60
FOLDER = Path(os.environ.get('MINI_SLOTS_DIR') or Path.home() / '.cache/mini-slots')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'NUMEXPR_NUM_THREADS')


def try_lock(handle) -> bool:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def project_of(folder) -> str:
    """catan if the path says so, or the Git checkout it is in: a review clone can be /tmp/r670."""
    folder = Path(folder)
    if 'catan' in str(folder):
        return 'catan'
    for parent in (folder, *folder.parents):
        for git in (parent / '.git', parent / '.git/config'):
            if git.is_file():
                return 'catan' if 'catan' in git.read_text(errors='replace') else 'other'
    return 'other'


def read(handle) -> str:
    handle.seek(0)
    return handle.read().strip()


def owner(text) -> str:
    """The project in a slot's text. Copies from before projects wrote ``pid 1 in FOLDER: CMD``."""
    first = text.split(' ', 1)[0]
    return first if first in PROJECTS else 'catan' if 'catan' in text.split(':', 1)[0] else 'other'


def waiting(project) -> list[tuple[int, str]]:
    """(size, kind) of the jobs of ``project`` that wait; size 0 is --quiet. A job locks its file while it waits."""
    found = []
    for kind in ('', '-short', '-night'):
        for n in range(SLOTS + 1):
            with open(FOLDER / f'waiting-{project}-{n}{kind}', 'a') as handle:
                found += [] if try_lock(handle) else [(n, kind)]
    return found


def night_end(now):
    """06:00 New York time if ``now`` is between 23:00 and 06:00 there, else None."""
    local = datetime.fromtimestamp(now, NEW_YORK)
    if 6 <= local.hour < 23:
        return None
    day = local.date() + timedelta(days=local.hour >= 23)
    return datetime(day.year, day.month, day.day, 6, tzinfo=NEW_YORK).timestamp()


def ps(pid, fields):
    """What ``ps`` says about one process, in the same words whatever the caller's time zone; None if it cannot say."""
    try:
        return subprocess.run(['ps', '-o', fields, '-p', str(pid)], capture_output=True, text=True, timeout=2,
                              env=os.environ | {'TZ': 'UTC', 'LC_ALL': 'C'}).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def started(pid):
    """When process ``pid`` started, so that a reused number is not taken for it; '' if it is gone, None if unknown."""
    try:
        os.getpgid(int(pid))
    except ProcessLookupError:
        return ''
    except PermissionError:
        pass
    text = ps(pid, 'stat=,lstart=')
    return text and ('' if text.startswith('Z') else text.partition(' ')[2].strip())


def live_bots() -> list[str]:
    """Marked bots that run, and those of which that is unknown."""
    marks = [(p.name[4:], p.read_text()) for p in FOLDER.glob('bot-*')]
    return [pid for pid, mark in marks if started(pid) in (mark, None)]


def reservations() -> list[tuple[float, float]]:
    return sorted(tuple(map(float, p.name.split('-')[1:3])) for p in FOLDER.glob('reserved-*'))


def clock(when) -> str:
    return f'{datetime.fromtimestamp(when, NEW_YORK):%Y-%m-%d %H:%M}'


class Reserved(RuntimeError):
    pass


def night_plan(minutes) -> tuple[str, float]:
    """(why a night job may not start now, or '', when it would be stopped). Asked while holding the turn."""
    now = time.time()
    morning = night_end(now)
    if not morning or morning - now < 2 * NIGHT_GRACE:
        return 'it is not between 23:00 and 06:00 in New York', 0
    end = min(now + minutes * 60, morning)
    for first, last in reservations():
        if now < last and first < end:
            raise Reserved(f'it would run until {clock(end)}, and {clock(first)} to {clock(last)} is reserved')
    if any(kind != '-night' for p in PROJECTS for _, kind in waiting(p)):
        return 'another job waits for a slot', end
    if shutil.disk_usage(FOLDER).free < NIGHT_FREE_BYTES:
        return f'under {NIGHT_FREE_BYTES / 1e9:g} GB of disk are free', end
    bots = live_bots()
    return f'live bot {bots[0]} runs' if bots else '', end


def fits(texts, project, size, kind) -> bool:
    """Whether a waiting job is within its share and, while a night job runs, leaves one slot free unless it is short."""
    if size == 0 or kind == '-night':
        return size == 0
    dark = kind != '-short' and any(text.split(' ')[1:2] == ['night'] for text in texts)
    return sum(owner(text) == project for text in texts) + size <= SHARE and not (dark and len(texts) + size > NIGHT_SLOTS)


def take(n, project, what, short=False, quiet=False, deadline=None, poll=1.0, night=None):
    """(``n`` locked slot files that say ``what``, when a night job must end), or (None, 0) at the deadline.

    One job collects at a time, so two large jobs never block each other. A job over its project's share gives up its
    turn until it is within the share or, if short, no job of another project that fits in that project's share waits.
    """
    FOLDER.mkdir(parents=True, exist_ok=True)
    slots = [open(FOLDER / f'slot-{i}', 'a+') for i in range(SLOTS)]
    kind, told, end = '-night' if night else '-short' if short else '', '', 0
    asked = open(FOLDER / f'waiting-{project}-{0 if quiet else n}{kind}', 'a')
    fcntl.flock(asked, fcntl.LOCK_SH)
    with open(FOLDER / 'turn', 'a') as turn:
        while True:
            while deadline and not try_lock(turn):
                if time.monotonic() > deadline:
                    return None, 0
                time.sleep(poll)
            fcntl.flock(turn, fcntl.LOCK_EX)
            held = [handle for handle in slots if try_lock(handle)]
            texts = [read(handle) for handle in slots if handle not in held]
            mine = sum(owner(text) == project for text in texts)
            why = f'{project} holds {mine} slots and may hold {SHARE}' + (
                ' while others wait' if short else f' (a job under {SHORT_MINUTES} minutes can use --short)')
            if night:
                why, end = night_plan(night)
                why = why or (f'{len(texts)} slots are busy, and {NIGHT_SLOTS} is the most at night'
                              if len(texts) + n > NIGHT_SLOTS else '')
            elif mine + n <= SHARE:
                why = f'a night job runs, and one of the {SLOTS} slots stays free'
            if (not why if night else fits(texts, project, 0 if quiet else n, kind)) or (short and len(held) >= n and not any(
                    fits(texts, p, *job) for p in PROJECTS if p != project for job in waiting(p))):
                while len(held) < n:
                    if deadline and time.monotonic() > deadline:
                        return None, 0
                    time.sleep(poll)
                    held += [handle for handle in slots if handle not in held and try_lock(handle)]
                for handle in held[n:]:
                    fcntl.flock(handle, fcntl.LOCK_UN)
                label = f'night until {clock(end)} ' if night else 'short ' if short else ''
                for handle in held[:n]:   # before the turn ends: the next job counts by it
                    handle.truncate(0)
                    handle.write(f'{project} {label}{what}')
                    handle.flush()
                return held[:n], end
            for handle in (*held, turn):
                fcntl.flock(handle, fcntl.LOCK_UN)
            if why != told:
                told = why
                print(f'mini_slot: waiting, {why}', file=sys.stderr, flush=True)
            time.sleep(poll)


def ended(child) -> bool:
    """Whether our child has exited, without collecting it. If ``ps`` cannot say, the child counts as running."""
    return (ps(child.pid, 'stat=') or '').startswith('Z')


def run_until(end, command, held) -> int:
    """Run ``command`` in a process group of its own and stop that group at ``end``. Signals nothing else."""
    def stop(*_):
        nonlocal end
        end = min(end, time.time() + NIGHT_GRACE)
    for number in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(number, stop)
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)   # if ignored, the system would collect the child and free its number
    # The alarm is a second stop for the command itself, should this process be killed.
    child = subprocess.Popen(command, start_new_session=True, pass_fds=[handle.fileno() for handle in held],
                             preexec_fn=lambda: signal.alarm(max(1, int(end - time.time()) + 1)))

    def send(number):   # only before child.wait(): until then its number, also the group's, cannot be reused
        try:
            os.killpg(child.pid, number)
        except (ProcessLookupError, PermissionError):   # macOS: a group of zombies cannot be signalled
            pass
    asked = False
    while time.time() < end and not ended(child):
        if not asked and time.time() >= end - NIGHT_GRACE:
            asked = True
            send(signal.SIGTERM)
        time.sleep(1)
    send(signal.SIGKILL)   # at the end, and for what an ended command left behind
    code = child.wait()
    if asked:
        print(f'mini_slot: STOPPED at the end of the night job ({clock(end)})', file=sys.stderr, flush=True)
        return 124
    return code if code >= 0 else 128 - code


def urgent_jobs() -> str:
    """What the running urgent jobs wrote, or '' if none runs. They share one lock."""
    with open(FOLDER / 'urgent', 'a+') as handle:
        if try_lock(handle):
            return ''
        handle.seek(0)
        return handle.read().strip() or 'starting'


def start_urgent(what):
    handle = open(FOLDER / 'urgent', 'a+')
    if try_lock(handle):   # no other urgent job: drop what earlier ones wrote
        handle.truncate(0)
    fcntl.flock(handle, fcntl.LOCK_SH)
    handle.write(what + '\n')
    handle.flush()
    return handle


def wait_quiet(max_load, deadline, poll=5.0) -> bool:
    since = started = None
    while True:
        now, busy = time.monotonic(), bool(urgent_jobs()) or not os.getloadavg()[0] < max_load
        last = (FOLDER / 'urgent').stat().st_mtime_ns   # changes at every urgent start, also one that ended between polls
        if busy:
            since = None
        elif since is None or last != started:
            since = now
        started = last
        if since is not None and now - since >= QUIET_SECONDS and now <= deadline:
            return True
        if now >= deadline:
            return False
        time.sleep(min(poll, deadline - now))


def status() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    turn = open(FOLDER / 'turn', 'a')
    try_lock(turn)   # looking at a free slot locks it for a moment: keep others from counting it as busy
    for i in range(SLOTS):
        with open(FOLDER / f'slot-{i}', 'a+') as handle:
            if try_lock(handle):
                print(f'slot {i}: free')
                continue
            text, minutes = read(handle), (time.time() - os.stat(handle.fileno()).st_mtime) / 60
            late = f' OVER ITS {SHORT_MINUTES} MINUTES' if text.startswith(owner(text) + ' short') and minutes > SHORT_MINUTES else ''
            print(f'slot {i}: busy {minutes:.0f} min{late}, {"" if text.startswith(PROJECTS) else owner(text) + " "}{text}')
    print('waiting: ' + (', '.join(f'{p}{kind} for {n or "a quiet machine"}' for p in PROJECTS for n, kind in waiting(p)) or 'none'))
    print('reserved: ' + (', '.join(f'{clock(a)} to {clock(b)}' for a, b in reservations() if b > time.time()) or 'none'))
    print(f'live bots: {", ".join(live_bots()) or "none marked"}')
    print(f'urgent: {urgent_jobs() or "none"}')
    print('load over 1, 5 and 15 minutes: ' + ', '.join(f'{x:.1f}' for x in os.getloadavg()))
    return 0


def reserve(first, last, project) -> int:
    # On the nights the clocks change a time can exist twice or not at all: take the widest reading.
    times = [[datetime.fromisoformat(text).replace(tzinfo=NEW_YORK, fold=fold).timestamp() for fold in (0, 1)] for text in (first, last)]
    first, last = min(times[0]), max(times[1])
    if not time.time() < first < last <= first + 12 * 3600:
        raise ValueError('a reservation starts in the future and lasts at most 12 hours')
    path = FOLDER / f'reserved-{first:.0f}-{last:.0f}-{project}'
    path.touch()
    print(f'reserved {clock(first)} to {clock(last)}; to cancel, delete {path}')
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index('--') if '--' in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-n', type=int, help='busy processes the job runs at once')
    ap.add_argument('--short', action='store_true', help=f'it ends within {SHORT_MINUTES} minutes')
    ap.add_argument('--project', choices=PROJECTS, help='default: from the current folder')
    ap.add_argument('--urgent', metavar='REASON')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--max-load', type=float, default=4.0, help='with --quiet: 1-minute load that counts as quiet')
    ap.add_argument('--wait', type=float, default=20.0, metavar='MINUTES', help='with --quiet: give up after this long')
    ap.add_argument('--night', type=float, metavar='MINUTES', help='a long job that may be stopped after MINUTES or at 06:00')
    ap.add_argument('--reserve', nargs=2, metavar=('START', 'END'))
    ap.add_argument('--live-bot', type=int, metavar='PID')
    ap.add_argument('--status', action='store_true')
    args, command = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if args.status:
        return status()
    project = args.project or project_of(Path.cwd())
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.reserve:
        try:
            return reserve(*args.reserve, project)
        except ValueError as error:
            ap.error(str(error))
    if args.live_bot:
        since = started(args.live_bot)
        if not since:
            ap.error(f'cannot find process {args.live_bot}')
        (FOLDER / f'new-{args.live_bot}').write_text(since)
        os.replace(FOLDER / f'new-{args.live_bot}', FOLDER / f'bot-{args.live_bot}')
        return 0
    if not 0 <= args.wait <= 1440:
        ap.error('--wait must be 0 to 1440 minutes')
    if not command:
        ap.error('the command goes after --')
    outer = os.environ.get('MINI_SLOT_HELD')   # a job inside a slot must not wait for a second one
    special = args.quiet or args.urgent is not None
    if special and (args.n or outer or (args.quiet and args.urgent is not None) or not (args.quiet or args.urgent.strip())):
        ap.error('--urgent REASON and --quiet stand alone: no -n, not both, and not inside another slot job')
    n = SLOTS if special else args.n or 1
    if args.night is not None and (special or args.short or outer or not 2 <= args.night <= 480 or n > NIGHT_SLOTS):
        ap.error(f'--night takes 2 to 480 minutes and -n up to {NIGHT_SLOTS}, without --short, --quiet, --urgent or an outer job')
    if not 1 <= n <= SLOTS:
        ap.error(f'-n must be 1 to {SLOTS}; run the job with fewer workers')
    if n > SHARE and not (special or args.short or args.night or outer):
        ap.error(f'-n above {SHARE} is more than one project may hold; use fewer workers, or --short under {SHORT_MINUTES} minutes')
    if outer and n > int(outer):
        ap.error(f'inside a job that holds {outer} slots; start the outer job with -n {n}')
    if not outer:
        start = time.time()
        deadline = time.monotonic() + args.wait * 60 if args.quiet else None
        what = f'pid {os.getpid()} in {Path.cwd().name}: {" ".join(command)[:120]}'
        try:
            held, end = ([start_urgent(f'{args.urgent} ({project} {what})')], 0) if args.urgent else take(
                n, project, what, args.short, args.quiet, deadline, night=args.night)
        except Reserved as error:
            print(f'mini_slot: REFUSED, {error}. The command did not run.', file=sys.stderr)
            return 75
        for handle in held or []:
            os.set_inheritable(handle.fileno(), True)
        ready = bool(held) and (not args.quiet or wait_quiet(args.max_load, deadline))
        load = round(os.getloadavg()[0], 1)
        with open(FOLDER / 'log.jsonl', 'a') as log:
            log.write(json.dumps({'time': int(start), 'waited_s': round(time.time() - start), 'n': 0 if args.urgent else n, 'ran': ready,
                                  'urgent': args.urgent, 'quiet': args.quiet, 'project': project, 'short': args.short, 'night': args.night, 'folder': Path.cwd().name,
                                  'load': load}) + '\n')
        if not ready:
            why = f'load {load}, limit {args.max_load:g}, urgent: {urgent_jobs() or "none"}' if held else 'other jobs hold slots'
            print(f'mini_slot: NOT QUIET after {args.wait:g} minutes ({why}). The command did not run.', file=sys.stderr)
            return 75
        os.environ['MINI_SLOT_HELD'] = str(n)
        if not special:
            os.nice(max(0, NICE - os.nice(0)))
    if not special:
        os.environ.update(dict.fromkeys(THREADS, '1'))   # one slot is one busy thread
    try:
        if args.night:
            return run_until(end, command, held)
        os.execvp(command[0], command)
    except OSError as error:
        print(f'mini_slot: {error}', file=sys.stderr)
        return 127


if __name__ == '__main__':
    sys.exit(main())
