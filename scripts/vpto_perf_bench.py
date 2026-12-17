"""Paired smoke probe, never a shard producer or a strength screen.

For data fields, integrate the matching #486 generator in an isolated checkout.
CPU uses process_time, excluding out-of-process opponents such as CatanRL. Compare wall time for the full table.
For a screen, use the #476 production matchup on the first #486 scratch seed,
rotating the candidate through all seats. Run under scripts/cython_run.py.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


FAST = 'plugin:scripts.vpto_perf:make:checkpoints/value-t15c'


def screen(cfg, rotation, fast):
    # Report full game time, including seat construction, without extracting rows.
    from tools.openhex.arena import play_game

    seed = cfg['smoke']['seed']
    specs = [FAST if fast else cfg['seats']['ours']] + [cfg['seat_options']['vp']] * 3
    trace = []
    cpu, wall = time.process_time(), time.perf_counter()
    game, _ = play_game(seed, rotation, specs, cfg['max_actions'], capture_replay=lambda table: trace.append(table.log))
    elapsed, used = time.perf_counter() - wall, time.process_time() - cpu
    if not game['healthy'] or game['truncated'] or len(trace) != 1 or not trace[0]:
        raise ValueError(game)
    raw = json.dumps(trace[0], sort_keys=True, separators=(',', ':')).encode()
    keys = ('seed', 'rotation', 'turns', 'actions', 'winner_position', 'healthy', 'rejected', 'bridge_errors')
    return dict(game={k: game[k] for k in keys}, cpu=used, wall=elapsed, replay=hashlib.sha256(raw).hexdigest(),
                rows=None)


def row_digest(rows):
    digest = hashlib.sha256()
    for turn, seat, bot, x, label in rows:
        digest.update(json.dumps([turn, seat, bot, label, x.dtype.str, x.shape]).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def measure(op, cfg, index, fast):
    seed = cfg['smoke']['seed'] + index
    if fast:
        cfg = dict(cfg, seats=dict(cfg['seats'], ours=FAST))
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
    parser.add_argument('--field', choices=('self', 'catanrl', 'gs', 'screen', 'external'), default='self')
    args = parser.parse_args()
    import random
    import torch
    from catan_ai import engine, arena_tiles
    from scripts import value_swap_seat as vs
    from scripts.openhex_build import OPENHEX_COMMIT, verify

    if args.field == 'screen':
        source = json.loads(Path('experiments/vp-to-stack.json').read_text())
        arm = next(m for m in source['matchups'] if m['name'] == 'prod-arm')
        if len(arm['opponents']) != 3 or len(set(arm['opponents'])) != 1:
            raise ValueError('expected three identical VP seats')
        cfg = dict(smoke={'seed': 21500000}, seats={'ours': arm['candidate']},
                   seat_options={'vp': arm['opponents'][0]}, max_actions=source['max_actions'],
                   openhex_commit=OPENHEX_COMMIT)
    else:
        if not all(Path(f).is_file() for f in ('scripts/onpolicy_rows.py', 'experiments/value-data-vpto-500k.json')):
            parser.error('data fields require #486 (f0b3c40c54fe2b1db7177847b1d160a5d3ad79c3) in an isolated checkout')
        from scripts import onpolicy_rows as op
        cfg = op.load_config('experiments/value-data-vpto-500k.json', smoke_seat='vpto')
    if cfg['seats']['ours'] != 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c':
        raise ValueError('unexpected VP+TO baseline')
    bot = vs.make_planner('checkpoints/value-t15c', random.Random(0), base=vs.FACTORY_BASES['make_r16_vp_to_seat'])
    threads = {k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS',
                                         'OPENBLAS_NUM_THREADS')}
    if (engine.BACKEND != 'cython' or os.getenv('PYTHONHASHSEED') != '0' or torch.get_num_threads() != 1
            or set(threads.values()) != {'1'} or verify()['commit'] != cfg['openhex_commit']
            or arena_tiles.bound_dtype() != 'float32' or subprocess.check_output(['git', 'status', '--porcelain'])):
        raise ValueError('expected clean pinned Cython producer, hash seed zero and one thread')
    opponents = {'self': {'ours'}, 'gs': {'gs'}, 'catanrl': {'catanrl'}, 'external': {'gs', 'catanrl'}}
    indices = range(4) if args.field == 'screen' else [
        i for i in range(cfg['smoke']['games'])
        if op.lineup(cfg, cfg['smoke']['seed'] + i, i)[1][1] in opponents[args.field]]
    runtime = {}
    if args.field in ('external', 'gs'):
        runtime['gs'] = op.goodsettler_identity()
    if args.field in ('external', 'catanrl'):
        from tools.openhex import catanrl
        runtime['catanrl'] = op.external_identity(cfg)
        if catanrl.runtime('openhex-v2-tight-batch').identity != runtime['catanrl']:
            raise ValueError('unexpected CatanRL runtime')
    if not indices:
        raise ValueError('no matched seeds')
    record = dict(head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  tiles=arena_tiles.identity(arena_tiles.attest(bot)), torch=str(torch.__version__), workers=1,
                  threads=threads, field=args.field, baseline=cfg['seats'], candidate=FAST,
                  external=runtime, screen_opponent=cfg['seat_options']['vp'], openhex=cfg['openhex_commit'])
    with args.out.open('x') as log:
        print(json.dumps(record), file=log, flush=True)
        for j, index in enumerate(indices):
            pair = {}
            order = bool((j // 2 if args.field == 'external' else j) % 2)
            for fast in (order, not order):
                if args.field == 'screen':
                    item = screen(cfg, index, fast)
                else:
                    item = measure(op, cfg, index, fast)
                    if 'gs' in item['game']['seats']:
                        op.check_goodsettler([item], runtime['gs'])
                pair['fast' if fast else 'base'] = item
                print(json.dumps(item), flush=True)
            print(json.dumps(pair), file=log, flush=True)
            if any(pair['fast'][k] != pair['base'][k] for k in ('replay', 'rows')):
                raise ValueError(f'parity failure at smoke index {index}')
        print(json.dumps(dict(matched=len(indices))), file=log)


if __name__ == '__main__':
    main()
