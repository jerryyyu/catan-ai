"""Paired CPU probe for #486 smoke games only. Run with python -m scripts.vpto_perf_bench under cython_run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def row_digest(rows):
    digest = hashlib.sha256()
    for turn, seat, bot, x, label in rows:
        digest.update(json.dumps([turn, seat, bot, label, x.dtype.str, x.shape]).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def measure(op, cfg, index, fast):
    seed = cfg['smoke']['seed'] + index
    if fast:
        cfg = dict(cfg, seats=dict(cfg['seats'], ours='plugin:scripts.vpto_perf:make:checkpoints/value-t15c'))
    cpu, wall = time.process_time(), time.perf_counter()
    result = op.play((seed, index, cfg))
    elapsed = time.perf_counter() - wall
    used = time.process_time() - cpu
    game = result['game']
    if result['skip'] or not game['healthy'] or any(game[k] for k in ('crash', 'truncated', 'rejected', 'plugin_errors')):
        raise ValueError(game)
    return dict(game=game, cpu=used, wall=elapsed, replay=hashlib.sha256(result['replay']).hexdigest(),
                rows=row_digest(result['rows']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--field', choices=('self', 'catanrl', 'gs'), default='self')
    args = parser.parse_args()
    import random
    import torch
    from catan_ai import engine, arena_tiles
    from scripts import onpolicy_rows as op, value_swap_seat as vs
    from scripts.openhex_build import verify

    cfg = op.load_config('experiments/value-data-vpto-500k.json', smoke_seat='vpto')
    bot = vs.make_planner('checkpoints/value-t15c', random.Random(0), base=vs.FACTORY_BASES['make_r16_vp_to_seat'])
    threads = {k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS',
                                         'OPENBLAS_NUM_THREADS')}
    if (engine.BACKEND != 'cython' or os.getenv('PYTHONHASHSEED') != '0' or torch.get_num_threads() != 1
            or set(threads.values()) != {'1'} or verify()['commit'] != cfg['openhex_commit']
            or arena_tiles.bound_dtype() != 'float32' or subprocess.check_output(['git', 'status', '--porcelain'])):
        raise ValueError('expected clean pinned Cython producer, hash seed zero and one thread')
    indices = [i for i in range(cfg['smoke']['games'])
               if op.lineup(cfg, cfg['smoke']['seed'] + i, i)[1][1] == ('ours' if args.field == 'self' else args.field)]
    if not indices:
        raise ValueError('no matched seeds')
    record = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  tiles=arena_tiles.identity(arena_tiles.attest(bot)), torch=str(torch.__version__), workers=1,
                  threads=threads, field=args.field, baseline=cfg['seats'], pairs=[])
    with args.out.open('x') as log:
        print(json.dumps(record), file=log, flush=True)
        for j, index in enumerate(indices):
            pair = {}
            for fast in (bool(j % 2), not bool(j % 2)):
                item = measure(op, cfg, index, fast)
                pair['fast' if fast else 'base'] = item
                print(json.dumps(item), flush=True)
            print(json.dumps(pair), file=log, flush=True)
            if any(pair['fast'][k] != pair['base'][k] for k in ('replay', 'rows')):
                raise ValueError(f'parity failure at smoke index {index}')
        print(json.dumps(dict(matched=len(indices))), file=log)


if __name__ == '__main__':
    main()
