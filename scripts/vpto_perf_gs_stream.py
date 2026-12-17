"""Two-table GoodSettler smoke replay. Offline only, never an arena qualification.

With the external OpenHex checkout, greenlet==3.5.6, NumPy and native dependencies:
PYTHONPATH=src:. PYTHONHASHSEED=0 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CATAN_TILES_ACCEL=1 python scripts/cython_run.py -- \
python -m scripts.vpto_perf_gs_stream /path/to/good-settler

One process. Excludes builds and tensor audits. Includes scheduling, input stacking,
output copies, table construction, game play and checking the full action log.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from contextvars import ContextVar
from copy import copy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from scripts import vpto_perf_gs_batch as probe
from tools.openhex import arena, goodsettler_accel as gs

# Only the two public smoke seeds from #520, uniform four-seat native GS at rotation zero.
# Hashes from retained serial action logs and the independent Mini B1 tensor audit.
ACTIONS = {
    18908200: 'e285989ee31f79d8db88bb79ba7f700540872f2c4d513de28f3a6d840b19636c',
    18908201: '670fbfaea36469c3297276454d0ec8b0718d0f6d64a1c2cb23191ad88d3be1be',
}
TENSORS = {
    18908200: 'ab04f54463c8fb097a6f17eafa07c7ca98e476c58b5aba7513bae366df1b549d',
    18908201: 'a1c772847f7d3e17b9b2903a5dd6bd6c4a4847b6fa6dedc537899eab1c265a2b',
}
RUNTIME = ContextVar('offline_gs_runtime')


def _seat(*, client, color, seed, arg):
    return gs.AccelSeat(client, color, RUNTIME.get(), 'uniform')


def _play(seed, runtime):
    traces = []

    def capture(table):
        raw = json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()
        traces.append(sha256(raw).hexdigest())

    token = RUNTIME.set(runtime)
    try:
        row, _ = arena.play_game(seed, 0, [f'plugin:{__name__}:_seat'] * 4, capture_replay=capture)
    finally:
        RUNTIME.reset(token)
    if (not row['healthy'] or row['truncated'] or any(row['rejected'] + row['bridge_errors'])
            or traces != [ACTIONS[seed]] or row['seed'] != seed):
        raise ValueError(f'game parity failed at {seed}')
    stats = [{k: row['plugin_diagnostics'][str(i)][k]
              for k in ('errors', 'actions', 'decisions', 'native_fallbacks')} for i in range(4)]
    return dict(stats=stats, trace=traces[0], **{k: row[k] for k in ('vp', 'winner_position', 'turns', 'actions')})


def schedule(order, play, forward):
    """Suspend only at logits. Resume each table with its own private output buffers."""
    from greenlet import greenlet, getcurrent

    if not order or len(set(order)) != len(order):
        raise ValueError('expected unique game keys')
    pending, results, widths = {}, {}, Counter()

    def request(obs, hidden, mask):
        if mask is None:
            raise ValueError('masked calls only')
        return getcurrent().parent.switch((obs, hidden, mask))

    def advance(seed, task, *args):
        value = task.switch(*args)
        if task.dead:
            results[seed] = value
        else:
            pending[seed] = task, value

    for seed in order:
        advance(seed, greenlet(play), seed, request)
    while pending:
        group, pending = pending, {}
        widths[len(group)] += 1
        inputs = [np.vstack(column) for column in zip(*(v for _, v in group.values()), strict=True)]
        y, h = forward(*inputs)
        if y.shape != inputs[2].shape or h.shape != inputs[1].shape:
            raise ValueError('incorrect batch output shape')
        for i, (seed, (task, _)) in enumerate(group.items()):
            advance(seed, task, (y[i].copy(), h[i:i+1].copy()))
    return results, dict(widths)


def checked_call(call, digest):
    def invoke(obs, hidden, mask):
        if mask is None:
            raise ValueError('masked calls only')
        for tensor in (obs, hidden, mask):
            update(digest, tensor)
        y, h = call(obs, hidden, mask)
        for tensor in (y, h):
            update(digest, tensor)
        return y, h
    return invoke


def update(digest, tensor):
    if not np.isfinite(tensor).all():
        raise ValueError('nonfinite tensor')
    digest.update(tensor.tobytes())


def run(runtime, candidate, order, audit=False):
    base = runtime.policy

    def play(seed, call):
        local = copy(runtime)
        digest = sha256() if audit else None
        local.policy = SimpleNamespace(initial=base.initial, logits=checked_call(call, digest) if audit else call)
        if candidate is not None:
            local.identity = dict(runtime.identity, backend='offline-batch-probe',
                                  accel_source_sha256=candidate.build_receipt['source_sha256'],
                                  accel_binary_sha256=candidate.build_receipt['binary_sha256'])
        result = _play(seed, local)
        if audit and digest.hexdigest() != TENSORS[seed]:
            raise ValueError(f'tensor parity failed at {seed}')
        return result

    start = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    if candidate is None:
        games = {seed: play(seed, base.logits) for seed in order}
        widths = {}
    else:
        games, widths = schedule(order, play, candidate.forward_batch)
    return games, dict(cpu=time.thread_time_ns()-cpu, wall=time.perf_counter_ns()-start, widths=widths)


def benchmark(runtime, candidate):
    seeds = tuple(ACTIONS)
    reference, _ = run(runtime, None, seeds, audit=True)
    for order in (seeds, seeds[::-1]):
        games, audit = run(runtime, candidate, order, audit=True)
        if games != reference or audit['widths'] != {2: 417, 1: 63}:
            raise ValueError('audit failed')
    pairs = []
    for i in range(8):
        pair = {}
        order = seeds[::(-1)**(i//2)]
        for arm, model in (('base', None), ('batch', candidate))[::(-1)**i]:
            games, pair[arm] = run(runtime, model, order)
            if games != reference or (model is not None and pair[arm]['widths'] != audit['widths']):
                raise ValueError('timed replay drift')
        pairs.append(pair)
    summary = {}
    for metric in ('wall', 'cpu'):
        ns = np.array([[pair[a][metric] for a in ('base', 'batch')] for pair in pairs])
        samples = ns[np.random.default_rng(42).integers(0, len(ns), (20000, len(ns)))].mean(1)
        summary[metric] = dict(games_per_second=(len(seeds)*1e9/ns.mean(0)).tolist(),
                               speedup=ns[:, 0].mean()/ns[:, 1].mean(),
                               paired_ci95=np.quantile(samples[:, 0]/samples[:, 1], [.025, .975]).tolist())
    return dict(games=reference, pairs_ns=pairs, summary=summary, tensor_sha256=TENSORS)


def main():
    from catan_ai import engine
    from tools.openhex.client import REFERENCE
    import greenlet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('home', type=Path)
    home = parser.parse_args().home.resolve()
    threads = ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')
    if engine.BACKEND != 'cython' or any(os.environ.get(k) != '1' for k in threads) or os.getenv('PYTHONHASHSEED') != '0':
        raise RuntimeError('requires Cython, hash seed zero and single math threads')
    git = lambda *args: subprocess.check_output(['git', *args], cwd=REFERENCE, text=True).strip()
    commit = git('rev-parse', 'HEAD')
    if commit != '77febb9ff7c16335ec4e2d79009129a834ca400d' or git('status', '--porcelain'):
        raise RuntimeError('expected clean pinned OpenHex')
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        mod = probe.isolated_module(root)
        rt = gs.AccelRuntime(home, root / 'base')
        stack.callback(rt.policy.close)
        weights, _ = gs._verify_goodsettler_home(home)
        candidate = mod.AccelPolicy(weights / 'model.safetensors', root / 'candidate')
        stack.callback(candidate.close)
        if (not rt.identity['accelerate'] or not candidate.lib.gs_accel_has_accelerate()
                or rt.identity['accel_source_sha256'] != probe.SOURCE
                or candidate.build_receipt['source_sha256'] != probe.VARIANT):
            raise RuntimeError('unexpected native kernel')
        print(json.dumps(dict(openhex=commit, greenlet=greenlet.__version__, base=rt.identity,
                              candidate=candidate.build_receipt, **benchmark(rt, candidate))))


if __name__ == '__main__':
    main()
