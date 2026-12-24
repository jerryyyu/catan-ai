#!/usr/bin/env python3
"""Wait for a job by process ID, by an end line in its log, or both. Never by name: a search for a name finds itself.

    python3 scripts/wait_done.py --pid 4242 --log runs/x.log --line 'ALL DONE' [--minutes 180]

Give both if you can: only then is a job that dies without its end line noticed. A log line counts if it starts with
``--line``, after an optional time stamp. One from before the wait counts only if it is the last line and the process
had already ended, or none was named. Exit 0: done. 1: the process ended without its end line. 2: no such process. 124: the time limit passed.
The exit code of another program's process cannot be read, so let the job write it in its end line.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import time

STAMP = re.compile(r'\[?\d{4}-\d\d-\d\d[ T]\d\d:\d\d:\d\d\S*( [A-Z]{2,5})?\]? *')


def started(pid) -> str:
    """When the process started, so a reused number is not taken for it. Empty if it is gone or a zombie."""
    out = subprocess.run(['ps', '-o', 'stat=,lstart=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    return '' if out.startswith('Z') else out.partition(' ')[2].strip()


def end_line(path, text, since):
    """(the first end line after byte ``since``, the last line of the log)"""
    data = Path(path).read_bytes() if Path(path).exists() else b''
    new = data[data.rfind(b'\n', 0, since) + 1 if since <= len(data) else 0:].splitlines()   # shorter: a new log
    *lines, last = [line.decode(errors='replace').strip() for line in new + (data.strip().splitlines()[-1:] or [b''])]
    return next((line for line in lines if STAMP.sub('', line, count=1).startswith(text)), None), last


def wait(pid, log, line, minutes, poll=5.0, every=300.0) -> tuple[int, str]:
    what = ' and '.join([f'process {pid}'] * bool(pid) + [f'"{line}" in {log}'] * bool(log))
    since = os.path.getsize(log) if log and os.path.exists(log) else 0
    first, begin, told = started(pid) if pid else '', time.monotonic(), 0.0
    while True:
        running = bool(first) and started(pid) == first   # before the log is read, since the end line comes first
        found, last = end_line(log, line, since) if log else (None, '')
        if not first and STAMP.sub('', last, count=1).startswith(line or '\n'):
            found = last
        passed = time.monotonic() - begin
        if found:
            return 0, f'DONE after {passed / 60:.0f} min: {found}'
        if pid and not first:
            return 2, f'NO PROCESS {pid}: it ended before this wait, or the number is wrong'
        if pid and not running:
            return ((1, f'GONE: process {pid} ended without a new "{line}" in {log}; its last line: {last}') if log
                    else (0, f'ENDED: process {pid}, exit code unknown'))
        if passed >= minutes * 60:
            return 124, f'TIME LIMIT of {minutes:g} min: still waiting for {what}'
        if passed >= told:
            print(f'waiting for {what}, {passed / 60:.0f} of {minutes:g} min', flush=True)
            told += every
        time.sleep(poll)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pid', type=int)
    ap.add_argument('--log')
    ap.add_argument('--line')
    ap.add_argument('--minutes', type=float, default=180)
    args = ap.parse_args()
    if bool(args.log) != bool(args.line) or not (args.pid or args.log) or args.pid in (os.getpid(), os.getppid()):
        ap.error('give --pid (not this shell), or --log with --line, or all three')
    code, text = wait(args.pid, args.log, args.line, args.minutes)
    print(text, flush=True)
    sys.exit(code)
