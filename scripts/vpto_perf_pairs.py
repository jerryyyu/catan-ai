"""Offline #487 + #489 comparison. Use only the eight #486 scratch seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch

from catan_ai import engine
from scripts import onpolicy_rows as op, vpto_perf_bench as bench, vpto_perf_stack as stack
from scripts.openhex_build import verify
from scripts.vpto_perf_identity import check_replays, check_seats, check_workload, outcomes, screen_slot
from tools.openhex import catanrl


def shard(cfg, number, fast, out, gs):
    cfg = dict(cfg, seats=dict(cfg['seats'], ours=stack.spec('vpto', fast)))
    indices = range(4 * number, 4 * number + 4)
    seeds = [cfg['smoke']['seed'] + i for i in indices]
    out.mkdir()
    wall, cpu = time.perf_counter(), time.process_time()
    results, observed = [], []
    for seed, i in zip(seeds, indices, strict=True):
        with stack.observe_game() as reports:
            results.append(op.play((seed, i, cfg)))
        observed.append(reports)
    op.check_goodsettler(results, gs)
    check_workload([r['game'] for r in results], number)
    if any(r['skip'] for r in results):
        raise ValueError('skipped smoke game')
    rec = op.write_complete_shard(out, 'smoke', number, seeds, results, 'offline-probe')
    elapsed, used = time.perf_counter() - wall, time.process_time() - cpu
    if op.complete(op.stem_of(out, 'smoke', number), 'smoke', number) != rec:
        raise ValueError('invalid shard')
    individual = [[r['sha256'], bench.row_digest(r['rows'])] for r in results]
    check_replays(out / f'smoke-{number:04d}.replays.jsonl.gz', individual)
    return dict(wall=elapsed, cpu=used, observed=observed, games=[r['game'] for r in results], rows=rec['rows'],
                arrays=rec['sha256']['npz'], sidecar=rec['sha256']['json'], replay=rec['sha256']['replays.jsonl.gz'],
                individual=individual)


def check_pair(pair, bindings, *, reuse=False):
    for tag in ('base', 'fast'):
        check_seats(pair[tag], tag == 'fast', bindings, reuse=reuse)
    a, b = pair['base'], pair['fast']
    keys = ['replay', 'rows']
    if 'games' in a:
        if outcomes(a['games']) != outcomes(b['games']):
            raise ValueError('per-game outcome parity failed')
        keys.extend(('arrays', 'sidecar', 'individual'))
    else:
        keys.append('game')
        for item in (a, b):
            if any(item['game']['rejected']) or any(item['game']['bridge_errors']):
                raise ValueError('invalid game')
    for key in keys:
        if a[key] != b[key]:
            raise ValueError(f'{key} parity failed')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('field', choices=['screen', 'data'])
    parser.add_argument('out', type=Path)
    parser.add_argument('--screen-seeds', type=int, choices=(1, 8),
                        help='rotate one or all eight reserved smoke seeds through all four seats')
    parser.add_argument('--reuse-setup', action='store_true',
                        help='compare #502 to identical #502 with per-board setup batch reuse')
    args = parser.parse_args()
    seats = stack
    if args.reuse_setup:
        if args.field != 'screen':
            parser.error('reuse requires a rotated screen')
        from scripts import vpto_perf_query as seats
        cache = None
    if args.field == 'data' and args.screen_seeds is not None:
        parser.error('--screen-seeds applies only to screen probes')
    cfg = op.load_config('experiments/value-data-vpto-500k.json', smoke_seat='vpto')
    limits = {k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS',
                                        'OPENBLAS_NUM_THREADS')}
    if (engine.BACKEND != 'cython' or torch.get_num_threads() != 1 or set(limits.values()) != {'1'}
            or os.getenv('PYTHONHASHSEED') != '0' or os.getenv('CATAN_TILES_ACCEL') != '1'
            or cfg['split'] != {'smoke': [21500000, 8]} or cfg['shard_games'] != 4
            or cfg['seats']['ours'] != stack.spec('vpto', False)
            or cfg['seat_options']['vp'] != stack.spec('vp', False)
            or verify()['commit'] != cfg['openhex_commit'] or subprocess.check_output(['git', 'status', '--porcelain'])):
        raise ValueError('unexpected producer, declaration or resource limits')
    from catan_ai import _tiles_accel
    from tools.openhex.fast_encode import load_library, verify_build
    _, encoder = load_library()
    record = dict(native_setup=encoder, head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                  binary=hashlib.sha256(Path(_tiles_accel.__file__).read_bytes()).hexdigest(),
                  backend=engine.BACKEND, workers=1, threads=limits, torch=str(torch.__version__),
                  field=args.field, openhex=cfg['openhex_commit'],
                  bindings={tag: {role: seats.runtime(role, tag == 'fast') for role in ('vp', 'vpto')}
                            for tag in ('base', 'fast')})
    if args.field == 'data':
        record.update(gs=op.goodsettler_identity(), crl=op.external_identity(cfg))
        if record['crl'] != catanrl.runtime('openhex-v2-tight-batch').identity:
            raise ValueError('wrong Greedy identity')
    else:
        if args.reuse_setup:
            record['contrast'] = '502-rotation'
        record['screen_seeds'] = args.screen_seeds or 1
        source = json.loads(Path('experiments/vp-to-stack.json').read_text())
        matchup = next(m for m in source['matchups'] if m['name'] == 'prod-arm')
        if matchup['candidate'] != stack.spec('vpto', False) or matchup['opponents'] != [stack.spec('vp', False)] * 3:
            raise ValueError('unexpected opponents')
    args.out.mkdir()
    with (args.out / 'pairs.jsonl').open('x') as log:
        print(json.dumps(record), file=log, flush=True)
        count = 2 if args.field == 'data' else 4 * record['screen_seeds']
        for i in range(count):
            pair = {}
            if args.field == 'screen':
                seed, rotation, fast_first = screen_slot(i)
            else:
                fast_first = bool(i % 2)
            for fast in (fast_first, not fast_first):
                tag = 'fast' if fast else 'base'
                if args.field == 'data':
                    pair[tag] = shard(cfg, i, fast, args.out / f'{tag}-{i}', record['gs'])
                else:
                    screen = dict(smoke={'seed': seed}, seats={'ours': seats.spec('vpto', fast)},
                                  seat_options={'vp': seats.spec('vp', fast)}, max_actions=source['max_actions'])
                    if args.reuse_setup:
                        pair[tag], cache = seats.measure(screen, rotation, fast, cache)
                    else:
                        with stack.observe_game() as reports:
                            pair[tag] = bench.screen(screen, rotation, False)
                        pair[tag]['observed'] = [reports]
            if args.field == 'screen':
                pair['order'] = list(pair)
            print(json.dumps(pair), file=log, flush=True)
            check_pair(pair, record['bindings'], reuse=args.reuse_setup)
        if args.field == 'data' and (record['gs'] != op.goodsettler_identity() or record['crl'] != op.external_identity(cfg)):
            raise ValueError('external identity drift')
        if verify_build() != encoder:
            raise ValueError('setup encoder changed during benchmark')
        print(json.dumps(dict(matched=count)), file=log)


if __name__ == '__main__':
    main()
