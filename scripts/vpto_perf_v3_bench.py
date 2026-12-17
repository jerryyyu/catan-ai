"""Paired parity and speed probe of the fast encoder-v3 VP+TO seat. Never a shard producer or a strength screen.

    scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 PYTHONHASHSEED=0 \\
        OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
        python -m scripts.vpto_perf_v3_bench --field self --games 50 --out runs/v3fast/self.jsonl

Each seed is played twice on a fresh table, once with the stock seat (``make_r16_vp_to_v3_seat``) and once with the
fast seat (``vpto_perf_v3.make_r16_vp_to_v3_fast_seat``) in the candidate slots, the order alternating by seed. The
candidate rotates through all four positions (rotation = index % 4). Fields: ``self`` (four candidate seats),
``vpto`` (candidate vs three R16-VP+TO t15c seats), ``catanrl`` (candidate vs three catanrl openhex-v2-tight-batch
seats), ``gs`` (candidate vs three GoodSettler ``uniform`` seats). Parity is the SHA-256 of the full OpenHex table log; any mismatch stops the run (rc 1). CPU and wall time are
per game (one worker, seat construction included, after one untimed warm-up pair); the summary bootstraps the ratio of totals over seeds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

STOCK = 'plugin:scripts.value_swap_seat:make_r16_vp_to_v3_seat:checkpoints/value-t16v3'
FAST = 'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:checkpoints/value-t16v3'
OPPONENTS = {
    'vpto': 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c',
    'catanrl': 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch',
    'gs': 'plugin:tools.openhex.goodsettler:make:uniform',
}
SEEDS = {'self': 31700000, 'vpto': 31710000, 'catanrl': 31720000, 'gs': 31730000}
MAX_ACTIONS = 5000
THREADS = ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')


def play(seed, rotation, field, fast):
    from tools.openhex.arena import play_game

    cand = FAST if fast else STOCK
    specs = [cand] * 4 if field == 'self' else [cand] + [OPPONENTS[field]] * 3
    trace = []
    cpu, wall = time.process_time(), time.perf_counter()
    game, _ = play_game(seed, rotation, specs, MAX_ACTIONS, capture_replay=lambda table: trace.append(table.log))
    elapsed, used = time.perf_counter() - wall, time.process_time() - cpu
    if not game['healthy'] or len(trace) != 1 or not trace[0]:
        raise ValueError(f'unhealthy game {seed}: {game}')
    raw = json.dumps(trace[0], sort_keys=True, separators=(',', ':')).encode()
    keys = ('seed', 'rotation', 'turns', 'actions', 'winner_position', 'truncated', 'healthy', 'rejected')
    return dict(game={k: game.get(k) for k in keys}, cpu=used, wall=elapsed, log_sha256=hashlib.sha256(raw).hexdigest())


def summary(pairs, reps=5000, seed=172):
    import numpy as np
    out = dict(matched=len(pairs), mismatches=sum(p['fast']['log_sha256'] != p['stock']['log_sha256'] for p in pairs),
               truncated=sum(bool(p['stock']['game']['truncated']) for p in pairs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(pairs), size=(reps, len(pairs)))
    for k in ('cpu', 'wall'):
        base = np.array([p['stock'][k] for p in pairs])
        quick = np.array([p['fast'][k] for p in pairs])
        ratios = base[idx].sum(1) / quick[idx].sum(1)
        out[k] = dict(stock_s=float(base.sum()), fast_s=float(quick.sum()), speedup=float(base.sum() / quick.sum()),
                      ci95=np.quantile(ratios, [.025, .975]).tolist())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--field', choices=('self', 'vpto', 'catanrl', 'gs'), required=True)
    parser.add_argument('--games', type=int, default=50)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from catan_ai import arena_tiles, engine
    from scripts.openhex_build import verify

    threads = {k: os.getenv(k) for k in THREADS}
    torch.set_num_threads(1)
    if (engine.BACKEND != 'cython' or os.getenv('PYTHONHASHSEED') != '0' or set(threads.values()) != {'1'}
            or arena_tiles.bound_dtype() != 'float32'):
        raise SystemExit('expected Cython, PYTHONHASHSEED=0, one thread and a bound float32 arena dtype')
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], text=True)
    record = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(), dirty=bool(dirty),
                  field=args.field, stock=STOCK, fast=FAST, opponents=OPPONENTS.get(args.field), seed0=SEEDS[args.field],
                  start=args.start, games=args.games, max_actions=MAX_ACTIONS, threads=threads,
                  torch=str(torch.__version__), openhex=verify()['commit'], workers=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # One untimed warm-up pair (imports, weights, kernel workspaces) on the seed before the block.
    for fast in (False, True):
        play(SEEDS[args.field] - 1, 0, args.field, fast)
    pairs = []
    started = time.perf_counter()
    with args.out.open('x') as log:
        print(json.dumps(record), file=log, flush=True)
        for index in range(args.start, args.start + args.games):
            seed, rotation = SEEDS[args.field] + index, index % 4
            pair = {}
            order = bool(index % 2)
            for fast in (order, not order):
                pair['fast' if fast else 'stock'] = play(seed, rotation, args.field, fast)
            pair['match'] = pair['fast']['log_sha256'] == pair['stock']['log_sha256']
            pairs.append(pair)
            print(json.dumps(pair), file=log, flush=True)
            print(index, pair['match'], round(pair['stock']['cpu'] / pair['fast']['cpu'], 3), flush=True)
            if not pair['match']:
                print(json.dumps(dict(mismatch=index)), file=log, flush=True)
                raise SystemExit(f'table-log mismatch at index {index} (seed {seed})')
        result = dict(summary=summary(pairs), elapsed_s=time.perf_counter() - started)
        print(json.dumps(result), file=log, flush=True)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
