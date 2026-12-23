#!/usr/bin/env python3
"""Run a job on the shared Mini only when a slot is free, at low priority. Standard library only.

    python3 scripts/mini_slot.py [-n WORKERS] -- CMD ARGS...     # one slot per busy process the job starts
    python3 scripts/mini_slot.py --status

It waits its turn, then becomes the job (exec), so signals, output and the exit code are the job's own. A slot is a
kernel file lock: it is freed when the job ends, however it ends. It never looks at or signals any other process.
Math libraries are held to one thread per process. Jobs start in the order they asked. Every start adds a line to ~/.cache/mini-slots/log.jsonl with how long it waited.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

SLOTS = 4   # Catan alone. 6 for the whole machine once every project uses this (docs/PROCESS_LOG.md, 2026-12-23)
NICE = 15
FOLDER = Path(os.environ.get('MINI_SLOTS_DIR') or Path.home() / '.cache/mini-slots')
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'NUMEXPR_NUM_THREADS')


def try_lock(handle) -> bool:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def take(n, poll=1.0):
    """``n`` locked slot files. One waiter collects at a time, so two large jobs never block each other."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    held, free = [], [open(FOLDER / f'slot-{i}', 'a+') for i in range(SLOTS)]
    with open(FOLDER / 'turn', 'a') as turn:
        fcntl.flock(turn, fcntl.LOCK_EX)
        while True:
            for handle in list(free):
                if len(held) < n and try_lock(handle):
                    held.append(handle)
                    free.remove(handle)
            if len(held) == n:
                return held
            time.sleep(poll)


def status() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for i in range(SLOTS):
        with open(FOLDER / f'slot-{i}', 'a+') as handle:
            free = try_lock(handle)
            handle.seek(0)
            print(f'slot {i}: {"free" if free else "busy, " + handle.read()}')
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cut = argv.index('--') if '--' in argv else len(argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-n', type=int, default=1, help='busy processes the job runs at once')
    ap.add_argument('--status', action='store_true')
    args, command = ap.parse_args(argv[:cut]), argv[cut + 1:]
    if args.status:
        return status()
    if not command:
        ap.error('the command goes after --')
    if not 1 <= args.n <= SLOTS:
        ap.error(f'-n must be 1 to {SLOTS}; run the job with fewer workers')
    outer = os.environ.get('MINI_SLOT_HELD')   # a job inside a slot must not wait for a second one
    if outer and args.n > int(outer):
        ap.error(f'inside a job that holds {outer} slots; start the outer job with -n {args.n}')
    if not outer:
        start = time.time()
        held = take(args.n)
        what = f'pid {os.getpid()} in {Path.cwd().name}: {" ".join(command)[:120]}'
        for handle in held:
            handle.truncate(0)
            handle.write(what)
            handle.flush()
            os.set_inheritable(handle.fileno(), True)
        with open(FOLDER / 'log.jsonl', 'a') as log:
            log.write(json.dumps({'time': int(start), 'waited_s': round(time.time() - start), 'n': args.n,
                                  'folder': Path.cwd().name, 'load': round(os.getloadavg()[0], 1)}) + '\n')
        os.environ['MINI_SLOT_HELD'] = str(args.n)
        os.nice(max(0, NICE - os.nice(0)))
    os.environ.update(dict.fromkeys(THREADS, '1'))   # one slot is one busy thread
    try:
        os.execvp(command[0], command)
    except OSError as error:
        print(f'mini_slot: {error}', file=sys.stderr)
        return 127


if __name__ == '__main__':
    sys.exit(main())
