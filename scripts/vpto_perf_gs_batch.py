"""Offline masked GoodSettler replay. Run under cython_run.py with -m
scripts.vpto_perf_gs_batch HOME PRIVATE_JSONL. No arena registration.
Timing covers frozen model calls only, excluding packing and queue delay.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from tools.openhex import goodsettler_accel as gs

SOURCE = '1aa679051fced52b59e7b12f898f4224fca43d9b57acc29b896fc991a691b5a8'
VARIANT = 'dcbe23d98af6a593c9061db251f25962293da137c5a0912d628080f0643b7668'
PACKED = '19fbb7cfcbeee1caf546c33c8d09e1df9746191a296c59dbbab3701a7b2030d3'
FUSED = 'c2244fe3e8a9d233b395efdeaf67edd1107c0e6c249c3bd51bbffe20eee5488b'
PAIRED = '26bba07706b94e0a0b0b6796b77e51e8186e9a4ca12ee089f5e493ea3beb0071'
FIXTURE = 'cfa71b083e7ec045db2377346f61aa519e506d86cb206942758842ec517215b7'


def isolated_module(root, *, pack=False, fuse=False, paired=False):
    fuse = fuse or paired
    src = gs.CPP_SOURCE.read_bytes()
    if sha256(src).hexdigest() != SOURCE:
        raise ValueError('requalify changed GoodSettler source')
    target = root / 'model.cpp'
    target.write_bytes(src)
    subprocess.run(['git', 'apply', '--no-index', '--unidiff-zero', '-'],
                   input=Path(__file__).with_suffix('.diff').read_bytes(), cwd=root, check=True)
    if sha256(target.read_bytes()).hexdigest() != VARIANT:
        raise ValueError('unexpected patched source')
    patches = []
    if pack or fuse:
        patches.append(('vpto_perf_gs_pack.diff', PACKED))
    if fuse:
        patches.append(('vpto_perf_gs_fuse.diff', FUSED))
    if paired:
        patches.append(('vpto_perf_gs_softmax.diff', PAIRED))
    for filename, expected in patches:
        patch = Path(__file__).with_name(filename)
        subprocess.run(['git', 'apply', '--no-index', '--unidiff-zero', '-'],
                       input=patch.read_bytes(), cwd=root, check=True)
        if sha256(target.read_bytes()).hexdigest() != expected:
            raise ValueError(f'unexpected source after {filename}')
    spec = importlib.util.spec_from_file_location('tools.openhex._probe', gs.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.CPP_SOURCE = target
    return mod


def capture(rt, requests):
    rows, states = [], {}
    single = rt.policy.logits

    def record(obs, hidden, mask):
        if mask is None:
            raise ValueError('masked calls only')
        inputs = obs.copy(), hidden.copy(), mask.copy()
        y, h = single(obs, hidden, mask)
        rows.append((*inputs, y.copy(), h.copy()))
        return y, h

    rt.policy.logits = record
    try:
        for req in requests:
            color, view = req['color'], req['view']
            if color not in states:
                board = rt.make_board_map(req['board'])
                rules = rt.R.OnlineRules()
                rules.variant = 'uniform'
                states[color] = dict(map=board, game=rt.make_game(board), turn=None,
                                     compose=0, rules=rules, hidden=rt.policy.initial())
            trade = next((t for t in view.get('trades', [])
                          if t['tradeId'] == req['trade_id']), None)
            rt.decide(states[color], view, req['mode'], trade, color)
    finally:
        rt.policy.logits = single
    if len(rows) != 445:
        raise ValueError('reference replay drift')
    return tuple(np.vstack(column) for column in zip(*rows))


def measure(policy, rows, width):
    obs, hidden, mask, logits, recurrent = rows
    if mask is None or width < 1 or not len(obs):
        raise ValueError('need masked rows and positive width')
    start = time.perf_counter_ns()
    results = [policy.forward_batch(obs[i:i+width], hidden[i:i+width], mask[i:i+width])
               for i in range(0, len(obs), width)]
    elapsed = time.perf_counter_ns() - start
    for label, actual, expected in zip(('logits', 'hidden'), zip(*results),
                                       (logits, recurrent), strict=True):
        x = np.vstack(actual)
        if (x.shape != expected.shape or x.dtype != np.float32 or expected.dtype != x.dtype
                or not np.isfinite(x).all() or x.tobytes() != expected.tobytes()):
            raise ValueError(f'{label} parity failed at width {width}')
    return elapsed


def main():
    from catan_ai import engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('home', type=Path)
    parser.add_argument('fixture', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pack', action='store_true',
                      help='compare pretransposed weights against the same exact batch implementation')
    mode.add_argument('--fuse', action='store_true',
                      help='compare prepacked weights with and without fused bias and GELU')
    mode.add_argument('--paired-softmax', action='store_true',
                      help='compare fused GELU against the same build with paired NEON softmax rows')
    args = parser.parse_args()
    threads = ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')
    if engine.BACKEND != 'cython' or any(os.environ.get(k) != '1' for k in threads):
        raise RuntimeError('requires Cython and one math thread')
    raw = args.fixture.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE:
        raise ValueError('unexpected private fixture')
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        mod = isolated_module(root, pack=args.fuse, fuse=args.paired_softmax)
        rt = gs.AccelRuntime(args.home, root / 'base')
        stack.callback(rt.policy.close)
        weights, _ = gs._verify_goodsettler_home(args.home)
        candidate = mod.AccelPolicy(weights / 'model.safetensors', root / 'variant')
        stack.callback(candidate.close)
        for policy, digest in ((rt.policy, SOURCE), (candidate, FUSED if args.paired_softmax else PACKED if args.fuse else VARIANT)):
            receipt = policy.build_receipt
            if (not receipt['accelerate'] or not policy.lib.gs_accel_has_accelerate()
                    or receipt['source_sha256'] != digest):
                raise RuntimeError('unexpected native kernel')
        rows = capture(rt, map(json.loads, raw.splitlines()))
        for width in (1, 2, 4, 8, 16):
            measure(candidate, rows, width)
            measure(candidate, tuple(x[::-1].copy() for x in rows), width)
        arms = [('main', rt.policy, 1), ('batch', candidate, 4)]
        if args.pack or args.fuse or args.paired_softmax:
            packed_root = root / 'packed'
            packed_root.mkdir()
            packed_mod = isolated_module(packed_root, pack=True, fuse=args.fuse, paired=args.paired_softmax)
            packed = packed_mod.AccelPolicy(weights / 'model.safetensors', packed_root / 'build')
            stack.callback(packed.close)
            if (not packed.build_receipt['accelerate'] or not packed.lib.gs_accel_has_accelerate()
                    or packed.build_receipt['source_sha256'] != (PAIRED if args.paired_softmax else FUSED if args.fuse else PACKED)):
                raise RuntimeError('unexpected packed kernel')
            for width in (1, 2, 4, 8, 16):
                measure(packed, rows, width)
                measure(packed, tuple(x[::-1].copy() for x in rows), width)
            arms = [('serial', candidate, 1), ('prepacked', packed, 1),
                    ('batch', candidate, 4), ('batch_prepacked', packed, 4)]
            if args.fuse:
                arms = [('prepacked', candidate, 1), ('fused', packed, 1),
                        ('batch_prepacked', candidate, 4), ('batch_fused', packed, 4)]
            if args.paired_softmax:
                arms = [('fused', candidate, 1), ('paired', packed, 1),
                        ('batch_fused', candidate, 4), ('batch_paired', packed, 4)]
        trials = [dict((name, measure(policy, rows, width))
                       for name, policy, width in arms[::(-1)**i]) for i in range(8)]
        print(json.dumps(dict(rows=len(rows[0]), fixture=FIXTURE, weights=gs.WEIGHTS_SHA256,
                              builds=[p.build_receipt for _, p, _ in arms], paired_ns=trials)))


if __name__ == '__main__':
    main()
