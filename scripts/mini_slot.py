#!/usr/bin/env python3
"""Run a job on the shared Mini only when a slot is free, at low priority. Standard library only.

    python3 scripts/mini_slot.py [-n WORKERS] -- CMD ARGS...     # one slot per busy process the job starts
    python3 scripts/mini_slot.py --urgent 'release build' -- CMD ARGS...   # skips the queue, at normal priority
    python3 scripts/mini_slot.py --quiet [--max-load 4] [--wait 20] -- CMD ARGS...   # a timing run on a quiet machine
    python3 scripts/mini_slot.py --status

It waits its turn, then becomes the job (exec), so signals, output and the exit code are the job's own. A slot is a
kernel file lock: it is freed when the job ends, however it ends. It never looks at or signals any other process.
Math libraries are held to one thread per process. Jobs start in the order they asked. Every start adds a line to ~/.cache/mini-slots/log.jsonl with how long it waited.

``--urgent`` takes no slot. Its reason is in the log, and in ``--status`` while it runs.
``--quiet`` takes every slot, then needs no urgent job and a load under ``--max-load`` for a full minute. If that does
not happen within ``--wait`` minutes it says so and exits 75 without running CMD. It cannot hold back work that uses no
slot, and an urgent job may still start during the run: the log shows it. Both leave the thread settings alone.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

SLOTS = 6   # for the whole machine, shared by every project (docs/PROCESS_LOG.md, 2026-12-23)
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


def take(n, deadline=None, poll=1.0):
    """``n`` locked slot files, or None at the deadline. One waiter collects at a time, so two large jobs never block
    each other."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    held, free = [], [open(FOLDER / f'slot-{i}', 'a+') for i in range(SLOTS)]
    with open(FOLDER / 'turn', 'a') as turn:
        while deadline and not try_lock(turn):
            if time.monotonic() > deadline:
                return None
            time.sleep(poll)
        fcntl.flock(turn, fcntl.LOCK_EX)
        while True:
            for handle in list(free):
                if len(held) < n and try_lock(handle):
                    held.append(handle)
                    free.remove(handle)
            if len(held) == n:
                return held
            if deadline and time.monotonic() > deadline:
                return None
            time.sleep(poll)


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
    for i in range(SLOTS):
        with open(FOLDER / f'slot-{i}', 'a+') as handle:
            free = try_lock(handle)
            handle.seek(0)
            print(f'slot {i}: {"free" if free else "busy, " + handle.read()}')
    print(f'urgent: {urgent_jobs() or "none"}')
    print('load over 1, 5 and 15 minutes: ' + ', '.join(f'{x:.1f}' for x in os.getloadavg()))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index('--') if '--' in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-n', type=int, help='busy processes the job runs at once')
    ap.add_argument('--urgent', metavar='REASON')
    ap.add_argument('--quiet', action='store_true')
    ap.add_argument('--max-load', type=float, default=4.0, help='with --quiet: 1-minute load that counts as quiet')
    ap.add_argument('--wait', type=float, default=20.0, metavar='MINUTES', help='with --quiet: give up after this long')
    ap.add_argument('--status', action='store_true')
    args, command = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if args.status:
        return status()
    if not 0 <= args.wait <= 1440:
        ap.error('--wait must be 0 to 1440 minutes')
    if not command:
        ap.error('the command goes after --')
    outer = os.environ.get('MINI_SLOT_HELD')   # a job inside a slot must not wait for a second one
    special = args.quiet or args.urgent is not None
    if special and (args.n or outer or (args.quiet and args.urgent is not None) or not (args.quiet or args.urgent.strip())):
        ap.error('--urgent REASON and --quiet stand alone: no -n, not both, and not inside another slot job')
    n = SLOTS if special else args.n or 1
    if not 1 <= n <= SLOTS:
        ap.error(f'-n must be 1 to {SLOTS}; run the job with fewer workers')
    if outer and n > int(outer):
        ap.error(f'inside a job that holds {outer} slots; start the outer job with -n {n}')
    if not outer:
        FOLDER.mkdir(parents=True, exist_ok=True)
        start = time.time()
        deadline = time.monotonic() + args.wait * 60 if args.quiet else None
        what = f'pid {os.getpid()} in {Path.cwd().name}: {" ".join(command)[:120]}'
        held = [start_urgent(f'{args.urgent} ({what})')] if args.urgent else take(n, deadline)
        for handle in held or []:
            if not args.urgent:
                handle.truncate(0)
                handle.write(what)
            handle.flush()
            os.set_inheritable(handle.fileno(), True)
        ready = bool(held) and (not args.quiet or wait_quiet(args.max_load, deadline))
        load = round(os.getloadavg()[0], 1)
        with open(FOLDER / 'log.jsonl', 'a') as log:
            log.write(json.dumps({'time': int(start), 'waited_s': round(time.time() - start), 'n': 0 if args.urgent else n, 'ran': ready,
                                  'urgent': args.urgent, 'quiet': args.quiet, 'folder': Path.cwd().name,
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
        os.execvp(command[0], command)
    except OSError as error:
        print(f'mini_slot: {error}', file=sys.stderr)
        return 127


if __name__ == '__main__':
    sys.exit(main())
