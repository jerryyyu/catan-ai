"""Run one step of a job so that a failed, stale, half-made or doubly started step can never pass as finished.

    python scripts/run_step.py --in data/DONE.json --pin nets/c02v.npz=<sha256> --out runs/x/score.json -- CMD ARGS...

Use it for each step of a run script instead of ``[ -s out ] || CMD``. ``<first out>.step.json`` records the command,
the code (committed src, scripts, tools, experiments), and the sha256 of every input and output.

- Finished and nothing differs: exit 0 without running. Anything differs: exit 2 and say what. Nothing is deleted.
- An output that this tool did not make is refused. A pinned input must match before anything runs.
- A failed command, a missing or empty output, or an input that changed during the run leaves no finished record.
- Settings in the environment are not recorded: put them in the command (``env NAME=value CMD``).
- Outputs are files, not folders. Each belongs to the first step that names it, also after a failure.
- An unfinished step is refused. Give it a new output path, or pass ``--resume`` if CMD continues from its own partial
  files. A trainer that refuses existing files (value_arms.py after its .pt, before DONE) needs the new path.
- One start at a time: the kernel drops the lock when the job dies, so a crash never leaves a stale claim.

``--made-at COMMIT`` accepts a completed step, never an unfinished one, made by the code of an earlier commit. Name it in the review ask.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = ('src', 'scripts', 'tools', 'experiments')


class StepError(RuntimeError):
    pass


def claim(path):
    """An exclusive lock on ``path``, held until every process that inherits the descriptor has ended."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, 'a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise StepError(f'already running: {path} is locked') from None
    return handle


def digest(path) -> str:
    """sha256 of a file, or of the names and contents of every file under a folder."""
    path = Path(path)
    if path.is_dir():
        files = [p for p in sorted(path.rglob('*')) if p.is_file()]
        if not files:
            raise StepError(f'{path} is empty')
        return hashlib.sha256(''.join(f'{p.relative_to(path)} {digest(p)}\n' for p in files).encode()).hexdigest()
    if not path.is_file() or not path.stat().st_size:
        raise StepError(f'{path} is missing or empty')
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def code(commit='HEAD') -> str:
    if commit == 'HEAD' and subprocess.run(['git', 'status', '--porcelain', '--', *CODE], capture_output=True).stdout:
        raise StepError('the code has uncommitted changes')
    listing = subprocess.run(['git', 'ls-tree', commit, *CODE], capture_output=True, text=True)
    if listing.returncode or not listing.stdout:
        raise StepError(f'cannot read the code at {commit}')
    return hashlib.sha256(listing.stdout.encode()).hexdigest()


def run(command, inputs, outputs, pins=None, made_at=None, resume=False) -> int:
    record = Path(str(Path(outputs[0]).resolve()) + '.step.json')
    outputs = sorted({str(Path(p).resolve()) for p in outputs})
    if any(Path(p).is_dir() for p in outputs):
        raise StepError('an output is a folder; name the files the step makes')
    locks = []
    try:
        for path in outputs:   # every output, in one order, until the record is written
            lock = claim(path + '.step.lock')
            locks.append(lock)
            lock.seek(0)
            if lock.read() not in ('', str(record)):
                raise StepError(f'{path} belongs to another step; use a new output path')
        for lock in locks:   # the owner stays after the lock is gone, so a retry cannot replace another step's file
            lock.seek(0)
            if not lock.read():
                lock.write(str(record))
                lock.flush()
        return locked(command, [*inputs, *(pins or {})], outputs, record, pins or {}, made_at, resume, locks)
    finally:
        for lock in locks:
            lock.close()


def locked(command, inputs, outputs, record, pins, made_at, resume, locks) -> int:
    def hashes():
        return {str(Path(p).resolve()): digest(p) for p in inputs}
    want = {'command': command, 'code': code(), 'inputs': hashes(), 'outputs': outputs}
    for path, sha in pins.items():
        if want['inputs'][str(Path(path).resolve())] != sha:
            raise StepError(f'{path} does not match its pin')
    if record.exists():
        old = json.loads(record.read_text())
        changed = [k for k in want if old.get(k) != want[k]]
        if changed == ['code'] and old.get('done') and made_at and old['code'] == code(made_at):
            changed = []
        if changed:
            raise StepError(f'{record} was made with a different {", ".join(changed)}; use a new output path')
        if old.get('done'):
            if old['done'] != {p: digest(p) for p in outputs}:
                raise StepError(f'an output changed after {record} was written')
            print(f'step already finished: {record}', flush=True)
            return 0
        if not resume:
            raise StepError(f'{record} is unfinished; use a new output path, or --resume if the command can continue')
    elif any(Path(p).exists() for p in outputs):
        raise StepError(f'an output exists without {record}; use a new output path')

    def write(body):
        tmp = record.with_name(record.name + '.tmp')
        tmp.write_text(json.dumps(body, indent=1))
        os.replace(tmp, record)
    write(want)
    rc = subprocess.run(command, pass_fds=[lock.fileno() for lock in locks]).returncode
    if rc:
        print(f'run_step: command failed (rc {rc})', file=sys.stderr)
        return rc if rc > 0 else 128 - rc
    if code() != want['code'] or hashes() != want['inputs']:
        raise StepError('the code or an input changed while the step ran')
    if any(Path(p).is_dir() for p in outputs):
        raise StepError('an output is a folder; name the files the step makes')
    write({**want, 'done': {p: digest(p) for p in outputs}})
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inputs', nargs='+', action='extend', default=[])
    ap.add_argument('--pin', action='append', default=[], metavar='FILE=SHA256')
    ap.add_argument('--out', nargs='+', action='extend', required=True)
    ap.add_argument('--made-at', metavar='COMMIT')
    ap.add_argument('--resume', action='store_true', help='CMD can continue its own unfinished output')
    if '--' not in argv or argv[-1] == '--':
        ap.error('the command goes after --')
    cut = argv.index('--')
    args = ap.parse_args(argv[:cut])
    try:
        return run(argv[cut + 1:], args.inputs, args.out, dict(p.rsplit('=', 1) for p in args.pin), args.made_at,
                   args.resume)
    except (StepError, OSError, ValueError) as error:
        print(f'run_step: REFUSED: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
