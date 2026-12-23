"""Run one step of a job so that a failed, stale, half-made or doubly started step can never pass as finished.

    python scripts/run_step.py --in data/DONE.json --pin nets/c02v.npz=<sha256> --out runs/x/score.json -- CMD ARGS...

Use it for each step of a run script instead of ``[ -s out ] || CMD``. ``<first out>.step.json`` records the command,
the code (committed src, scripts, tools, experiments), and the sha256 of every input and output.

- Finished and nothing differs: exit 0 without running. Anything differs: exit 2 and say what. Nothing is deleted.
- An output that this tool did not make is refused. A pinned input must match before anything runs.
- A failed command, a missing or empty output, or an input that changed during the run leaves no finished record.
- After a crash the same step runs again, so CMD must resume or replace its own partial output.
- One start at a time: the kernel drops the lock when the job dies, so a crash never leaves a stale claim.

``--made-at COMMIT`` accepts a step finished by the code of an earlier commit. Name it in the review ask.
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
    handle = open(path, 'a')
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
    listing = subprocess.run(['git', 'ls-tree', commit, *CODE], capture_output=True, text=True)
    if listing.returncode or not listing.stdout:
        raise StepError(f'cannot read the code at {commit}')
    return hashlib.sha256(listing.stdout.encode()).hexdigest()


def run(command, inputs, outputs, pins=None, made_at=None) -> int:
    if subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', *CODE]).returncode:
        raise StepError('tracked code has uncommitted changes')
    outputs = [str(Path(p).absolute()) for p in outputs]
    record = Path(outputs[0] + '.step.json')
    with claim(outputs[0] + '.step.lock') as lock:
        def hashes():
            return {str(Path(p).absolute()): digest(p) for p in [*inputs, *(pins or {})]}
        want = {'command': command, 'code': code(), 'inputs': hashes(), 'outputs': outputs}
        for path, sha in (pins or {}).items():
            if want['inputs'][str(Path(path).absolute())] != sha:
                raise StepError(f'{path} does not match its pin')
        if record.exists():
            old = json.loads(record.read_text())
            changed = [k for k in want if old.get(k) != want[k]]
            if changed == ['code'] and made_at and old.get('code') == code(made_at):
                changed = []
            if changed:
                raise StepError(f'{record} was made with a different {", ".join(changed)}; use a new output path')
            if old.get('done'):
                if old['done'] != {p: digest(p) for p in outputs}:
                    raise StepError(f'an output changed after {record} was written')
                print(f'step already finished: {record}', flush=True)
                return 0
        elif any(Path(p).exists() for p in outputs):
            raise StepError(f'an output exists without {record}; use a new output path')

        def write(body):
            tmp = record.with_name(record.name + '.tmp')
            tmp.write_text(json.dumps(body, indent=1))
            os.replace(tmp, record)
        write(want)
        rc = subprocess.run(command, pass_fds=(lock.fileno(),)).returncode
        if rc:
            print(f'run_step: command failed (rc {rc})', file=sys.stderr)
            return rc if rc > 0 else 128 - rc
        if hashes() != want['inputs']:
            raise StepError('an input changed while the step ran')
        write({**want, 'done': {p: digest(p) for p in outputs}})
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--in', dest='inputs', nargs='+', action='extend', default=[])
    ap.add_argument('--pin', action='append', default=[], metavar='FILE=SHA256')
    ap.add_argument('--out', nargs='+', action='extend', required=True)
    ap.add_argument('--made-at', metavar='COMMIT')
    if '--' not in argv or argv[-1] == '--':
        ap.error('the command goes after --')
    cut = argv.index('--')
    args = ap.parse_args(argv[:cut])
    try:
        return run(argv[cut + 1:], args.inputs, args.out, dict(p.rsplit('=', 1) for p in args.pin), args.made_at)
    except (StepError, OSError, ValueError) as error:
        print(f'run_step: REFUSED: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
