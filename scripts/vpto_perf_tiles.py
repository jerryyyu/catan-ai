"""Offline kernel diagnostic. Invoke with scripts/cython_run.py -- python -m scripts.vpto_perf_tiles."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np

from catan_ai import _tiles_accel as native, engine, tiles_value as tv


def paired(net, x, funcs):
    """Alternate kernel order. The interval describes timing noise on this fixed input."""
    results = [np.empty(len(x), dtype='float32') for _ in funcs]
    timings = np.empty((12, 2, 2))
    calls = max(2, 96 // len(x))
    for i in range(-2, len(timings)):
        for j in (i % 2, 1 - i % 2):
            fn, out = funcs[j], results[j]
            wall, cpu = time.perf_counter_ns(), time.process_time_ns()
            for _ in range(calls):
                fn(net._native_engine, x, out, True)
            if i >= 0:
                timings[i, j] = (time.perf_counter_ns() - wall, time.process_time_ns() - cpu)
        if results[0].tobytes() != results[1].tobytes():
            raise ValueError(f'timed parity failed at {len(x)}')
    samples = np.random.default_rng(172).integers(len(timings), size=(5000, len(timings)))
    report = dict(batch=len(x), calls=calls, paired_ns=timings.astype(int).tolist())
    for k, name in enumerate(('wall', 'cpu')):
        base, fast = timings[:, :, k].sum(axis=0)
        a, b = timings[samples, :, k].sum(axis=1).T
        report[name] = dict(speedup=base / fast, ci95=np.quantile(a / b, [.025, .975]).tolist(),
                            rows_s=(len(x) * calls * len(timings) * 1e9 / np.array([base, fast])).tolist())
    return report


def replay_batches(net, path, functions):
    """Preserve the original per-call 128-row partition and compare all logits."""
    with np.load(path, allow_pickle=False) as saved:
        batches = [saved[key] for key in saved.files]
    if not batches or any(x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != tv.WIDTH
                          or not x.flags.c_contiguous or not len(x) for x in batches):
        raise ValueError('expected contiguous float32 batches')
    chunks = [x[i:i+128] for x in batches for i in range(0, len(x), 128)]
    results = [[np.empty(len(x), dtype=np.float32) for x in chunks] for _ in functions]
    timings = np.zeros((8, 2, 2), dtype=np.int64)
    # Pair adjacent chunks to reduce drift from P/E-core migration.
    for rep in range(-2, len(timings)):
        for i, x in enumerate(chunks):
            first = (i + rep) % 2
            for arm in (first, 1 - first):
                out = results[arm][i]
                out.fill(np.nan)
                wall, cpu = time.perf_counter_ns(), time.process_time_ns()
                functions[arm](net._native_engine, x, out, True)
                if rep >= 0:
                    timings[rep, arm] += (time.perf_counter_ns() - wall, time.process_time_ns() - cpu)
        for a, b in zip(*results, strict=True):
            if not np.isfinite(a).all() or a.tobytes() != b.tobytes():
                raise ValueError('setup logit mismatch')
    digest = hashlib.sha256(b''.join(x.tobytes() for x in results[0])).hexdigest()
    samples = np.random.default_rng(173).integers(len(timings), size=(5000, len(timings)))
    stats = dict(rows=sum(map(len, batches)), batches=len(batches), fixture=hashlib.sha256(path.read_bytes()).hexdigest(),
                 paired_ns=timings.tolist(), logits=digest, functions=[fn.__name__ for fn in functions])
    for k, name in enumerate(('wall', 'cpu')):
        values = timings[:, :, k]
        times = values.sum(axis=0)
        base, fast = values[samples].sum(axis=1).T
        stats[name] = dict(speedup=times[0]/times[1], ci95=np.quantile(base/fast, [.025, .975]).tolist(),
                           rows_s=(len(timings)*stats['rows']*1e9/times).tolist())
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--query', action='store_true', help='compare compact projection against one final query')
    parser.add_argument('--setup-fixtures', type=Path, help='recorded setup batches for --query')
    parser.add_argument('--interleaved', action='store_true', help='compare query vs four-row LayerNorm')
    parser.add_argument('--packed', action='store_true', help='compare interleaved vs first-layer tile reuse')
    parser.add_argument('--qk8', action='store_true', help='compare packed vs eight-query native attention')
    args = parser.parse_args()
    if args.qk8 and (args.packed or args.query or args.interleaved):
        parser.error('use --qk8 alone or with --setup-fixtures')
    if args.packed and (args.query or args.interleaved):
        parser.error('use --packed alone or with --setup-fixtures')
    if args.interleaved and (args.query or args.setup_fixtures):
        parser.error('use --interleaved alone')
    if args.setup_fixtures and not (args.query or args.packed or args.qk8):
        parser.error('setup fixture comparison requires --query, --packed or --qk8')
    funcs = ((native.forward_global_f32, native.forward_query_f32) if args.query else
             (native.forward_f32, native.forward_global_f32))
    if args.interleaved:
        funcs = native.forward_query_f32, native.forward_interleaved_f32
    if args.packed:
        funcs = native.forward_interleaved_f32, native.forward_packed_f32
    if args.qk8:
        funcs = native.forward_packed_f32, native.forward_qk8_f32
    limits = {k: os.getenv(k) for k in ('VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS',
                                         'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')}
    if (engine.BACKEND != 'cython' or not native.HAS_ACCELERATE or set(limits.values()) != {'1'}
            or os.getenv('CATAN_TILES_ACCEL') != '1' or subprocess.check_output(['git', 'status', '--porcelain'])):
        raise RuntimeError('expected a clean Cython build with single-thread Accelerate')
    record = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  binary=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(), backend=engine.BACKEND,
                  kernel='accelerate', functions=[f.__name__ for f in funcs], workers=1, limits=limits,
                  platform=platform.platform(),
                  python=platform.python_version(), numpy=np.__version__, seed=172, models={})
    for stem in ('value-t15c', 'value_tiles_va_p1'):
        path = Path('checkpoints') / stem
        net = tv.TilesValueNet(path, dtype='float32')
        if net._native_mod is not native or net.dtype_name != 'float32':
            raise RuntimeError(f'{stem} did not bind native float32')
        if args.setup_fixtures:
            file = 'p1.npz' if stem.endswith('p1') else 'value.npz'
            record['models'][stem] = dict(dtype=net.dtype_name, weights=net.meta['npz_sha256'],
                                           timing=replay_batches(net, args.setup_fixtures / file, funcs))
            continue
        with np.load(path.with_suffix('.npz')) as data:
            fixture = np.ascontiguousarray(data['parity_x'], dtype='float32')
        rng = np.random.default_rng(record['seed'])
        digest = hashlib.sha256()
        for size in range(1, 129):
            for raw in (True, False):
                x = fixture[rng.integers(len(fixture), size=size)] if raw else rng.standard_normal(
                    (size, tv.WIDTH), dtype=np.float32)
                a = net._native_forward(x, raw)
                b = np.full_like(a, np.nan)
                funcs[1](net._native_engine, x, b, raw)
                if not np.isfinite(b).all() or a.tobytes() != b.tobytes():
                    raise ValueError(f'{stem} mismatch at {size=} {raw=}')
                digest.update(b.tobytes())
        record['models'][stem] = dict(dtype=net.dtype_name, weights=net.meta['npz_sha256'],
                                      parity_sha256=digest.hexdigest(), export_error=net.parity_max_abs_diff,
                                      timings=[paired(net, fixture[np.arange(n) % len(fixture)], funcs)
                                               for n in (1, 4, 8, 16, 24, 64, 128)])
    print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    main()
