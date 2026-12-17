"""Shared helpers for the learning loop: atomic, never-overwriting writes, digests and the event log.

Every line the loop writes goes to ``<root>/loop.log`` as ``YYYY-mm-dd HH:MM:SS ET <msg>`` (the
``screen_launch`` form) and, when an events file is configured, as ``mm-dd HH:MM QUEUE <msg>``. The message
vocabulary is fixed so a watcher can parse it: ``START``, ``END``, ``STOP``, ``AWAIT``, ``QUEUE DONE`` and
``QUEUE STOPPED`` (see ``EVENT_RE``).
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
HEX40 = re.compile(r'[0-9a-f]{40}')
# Watcher contract: every loop event line matches exactly one of these (timestamp stripped).
EVENT_RE = re.compile(r'^(START|END|STOP|AWAIT|QUEUE DONE|QUEUE STOPPED|HOLD|NOTE) (loop-c\d{2}(-[a-z_]+)?|loop)\b.*$')


class LoopError(RuntimeError):
    """A guard or integrity refusal: the loop stops (fail closed) and nothing further runs."""


class ReadFailed(LoopError):
    """A path exists (or may exist) but could not be read: never treated as absent, never a reason to retry a job."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical(obj) -> bytes:
    """The byte form every rendered declaration and receipt is written in (and hashed in)."""
    return (json.dumps(obj, indent=1, sort_keys=False, ensure_ascii=False) + '\n').encode()


def write_new(path: Path, obj) -> str:
    """Publish ``obj`` at ``path`` once: temporary file + exclusive link. Refuses if ``path`` exists.

    Sealed receipts are never replaced (preserve completed results); returns the sha256 written.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(obj)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    try:
        os.link(tmp, path)
    except FileExistsError as error:
        raise LoopError(f'{path} already exists (sealed results are never overwritten)') from error
    finally:
        tmp.unlink(missing_ok=True)
    return sha256_bytes(data)


def write_replace(path: Path, obj) -> None:
    """Atomically replace a mutable file (state.json, status.json); never used for sealed receipts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(canonical(obj))
    os.replace(tmp, path)


def read_json(path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise LoopError(f'cannot read {path}: {error}') from error
    if not isinstance(data, dict):
        raise LoopError(f'{path}: not a JSON object')
    return data


def now_et() -> datetime:
    return datetime.now(ET)


class EventLog:
    """Append-only loop log (and optional events file). ``clock`` is injectable for tests."""

    def __init__(self, path: Path, events: Path | None = None, clock=now_et, echo=True):
        self.path, self.events, self.clock, self.echo = Path(path), events and Path(events), clock, echo
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        if not EVENT_RE.match(msg):
            raise LoopError(f'event line outside the watcher vocabulary: {msg!r}')
        now = self.clock()
        with self.path.open('a') as handle:
            handle.write(f'{now:%Y-%m-%d %H:%M:%S} ET {msg}\n')
        if self.events:
            with self.events.open('a') as handle:
                handle.write(f'{now:%m-%d %H:%M} QUEUE {msg}\n')
        if self.echo:
            print(msg, flush=True)


def strip_stamp(line: str) -> str:
    """``2026-12-17 10:00:00 ET START ...`` -> ``START ...``."""
    parts = line.rstrip('\n').split(' ', 3)
    return parts[3] if len(parts) == 4 and parts[2] == 'ET' else line.rstrip('\n')
