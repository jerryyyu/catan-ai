"""Arena opponent: our from-scratch bot (project catan-scratch), on a network no release has seen.

    plugin:tools.openhex.scratch_opponent:make:indep-v1

Its code, library and network stay outside the repository in ``runs/external/catan-scratch/<name>/``: ``scratch_seat.py``,
``libagent.dylib`` and ``net.bin``, from the commit and with the hashes in ``scratch_opponent.json``. The library is compiled on
each host, so its hash is recorded, not pinned across hosts; the sources it was built from are pinned.

An opponent only, for a measurement. Release 24's playouts use another network of the same project (``fastroll-1m``), which
is refused here: against its own playout network that release would know its opponent exactly.
"""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / 'runs' / 'external' / 'catan-scratch'
PINS = Path(__file__).with_name('scratch_opponent.json')
SEAT = 'plugin:tools.openhex.scratch_opponent:make'
PLAYOUT_NET = '709e92cabbeeca0753f83161d17d040aa636ffc9a3cab4ff44fc3bdb6f102481'   # lookahead.NET_SHA256
IDENTITY = ('name', 'commit', 'net_sha256', 'seat_sha256', 'library_sha256', 'options')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(name):
    """The checked identity of the installed bot ``name``; raises ValueError on anything missing or different."""
    pins = json.loads(PINS.read_text()).get(name)
    if pins is None:
        raise ValueError(f'unknown from-scratch opponent {name!r}')
    home = HOME / name
    files = {k: home / f for k, f in (('net', 'net.bin'), ('seat', 'scratch_seat.py'), ('library', 'libagent.dylib'))}
    missing = [f.name for f in (*files.values(), home / 'BUILD.json') if not f.is_file()]
    if missing:
        raise ValueError(f'{home}: missing {missing}')
    build = json.loads((home / 'BUILD.json').read_text())
    found = {k: _sha(f) for k, f in files.items()}
    if found['net'] == PLAYOUT_NET:
        raise ValueError(f"{name}: this is Release 24's own playout network")
    if found['net'] != pins['net_sha256'] or found['seat'] != pins['seat_sha256']:
        raise ValueError(f'{name}: network or seat code differs from {PINS.name}')
    if build.get('commit') != pins['commit'] or build.get('library_sha256') != found['library']:
        raise ValueError(f'{name}: the library was not built from {pins["commit"][:12]} as recorded')
    return {'name': name, 'commit': pins['commit'], 'net_sha256': found['net'], 'seat_sha256': found['seat'],
            'library_sha256': found['library'], 'options': pins['options']}


@functools.lru_cache(maxsize=4)
def _load(name):
    ident = identity(name)
    os.environ['SCRATCH_LIB'] = str(HOME / name / 'libagent.dylib')
    spec = importlib.util.spec_from_file_location(f'scratch_seat_{name.replace("-", "_")}', HOME / name / 'scratch_seat.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return ident, module


def make(*, client, color, seed, arg):
    ident, module = _load(arg)
    seat = module.make(client=client, color=color, seed=seed, arg=f'{HOME / arg / "net.bin"}:{ident["options"]}')
    own = seat.arena_diagnostics
    seat.arena_diagnostics = lambda: {**own(), 'runtime': dict(ident)}
    return seat
