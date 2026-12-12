"""Generate one sealed shard of full four-seat catanrl self-play replays."""

import argparse
import concurrent.futures
import gzip
from itertools import repeat
import json
import multiprocessing
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND  # noqa: E402
from scripts._worker_env import single_thread_blas  # noqa: E402
from scripts.artifact_guard import publish, refuse_existing, sha256  # noqa: E402
from scripts.openhex_build import verify  # noqa: E402
from scripts.openhex_replay_rows import game_rows  # noqa: E402
from tools.openhex.arena import external_poll_summary, resolve_workers, source_revision  # noqa: E402
from tools.openhex.catanrl import identity, probe  # noqa: E402
from tools.openhex.catanrl_selfplay import SELFPLAY_VARIANT, generate_game  # noqa: E402


def generate_shard(config_path, out, shard):
    config_digest = sha256(config_path)
    config = json.loads(config_path.read_text())
    source = source_revision()
    if (config['kind'] != 'openhex-catanrl-selfplay' or config['status'] != 'ready'
            or BACKEND != 'cython' or source['dirty']):
        raise SystemExit('a clean Cython producer and ready self-play declaration are required')
    first, count = config['seeds']
    size = config['shard_games']
    start = shard * size
    if not 0 <= start < count:
        raise SystemExit('shard is outside the declared seed block')
    seeds = range(first + start, first + min(start + size, count))
    data_path = out / f'shard-{shard:05d}.jsonl.gz'
    receipt_path = out / f'shard-{shard:05d}.receipt.json'
    refuse_existing(data_path, receipt_path)
    variant = config.get('variant', SELFPLAY_VARIANT)
    if not variant:
        raise SystemExit('self-play requires a pinned OpenHex compatibility variant')
    workers = min(resolve_workers(config['workers']), len(seeds))
    comparator = probe(variant)
    if comparator.get('local_critic_sha256') != config.get('local_critic_sha256'):
        raise SystemExit('the local critic differs from the self-play declaration')
    if comparator.get('graph_kernel') != config.get('graph_kernel'):
        raise SystemExit('the graph kernel build differs from the self-play declaration')
    if comparator.get('residual_kernel') != config.get('residual_kernel'):
        raise SystemExit('the residual kernel build differs from the self-play declaration')
    openhex = verify()
    out.mkdir(parents=True, exist_ok=True)
    os.environ['PYTHONHASHSEED'] = '0'
    receipt = {'kind': 'openhex-catanrl-selfplay-shard-v1', 'source': source, 'config': config,
               'config_sha256': config_digest, 'comparator': comparator, 'openhex': openhex,
               'shard': shard, 'engine_backend': BACKEND, 'workers': workers, 'games': []}
    diagnostics = []
    started = perf_counter()

    def write(path):
        context = multiprocessing.get_context('spawn')
        with (single_thread_blas(workers), path.open('wb') as output, gzip.GzipFile(filename='', fileobj=output, mode='wb', mtime=0) as stream,
              concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool):
            results = pool.map(generate_game, seeds, repeat(config['max_actions']), repeat(variant))
            for index, (row, replay) in enumerate(results):
                record = {k: row[k] for k in ('seed', 'winner_position', 'turns', 'actions', 'healthy', 'truncated',
                                             'crash', 'rejected', 'action_trace_sha256')}
                plugin = row.get('plugin_diagnostics', {})
                diagnostics.append({'plugin_diagnostics': plugin})
                record['native_fallbacks'] = sum(p['native_fallbacks'] for p in plugin.values())
                if replay is not None:
                    if index < config['audit_games_per_shard']:
                        rows, stats = game_rows(replay)
                        if len(rows) != 4 * stats['turns_ended']:
                            raise ValueError('a replay fold lost a seat or a turn')
                        record['audited_value_rows'] = len(rows)
                    stream.write(json.dumps(replay, separators=(',', ':')).encode() + b'\n')
                record['exported'] = replay is not None
                receipt['games'].append(record)
        if (identity(ROOT / 'runs/external/catanrl', variant) != comparator
                or verify() != openhex or source_revision() != source or sha256(config_path) != config_digest):
            raise SystemExit('self-play producer identity changed during the shard')

    publish(data_path, write)
    receipt['elapsed_s'] = perf_counter() - started
    receipt['external_poll_ms'] = external_poll_summary(diagnostics)
    receipt['compressed_bytes'] = data_path.stat().st_size
    receipt['data_sha256'] = sha256(data_path)
    receipt['completed_games'] = sum(g['exported'] for g in receipt['games'])
    receipt['truncated_games'] = sum(g['truncated'] for g in receipt['games'])
    receipt['unhealthy_games'] = sum(not g['healthy'] for g in receipt['games'])
    publish(receipt_path, lambda path: path.write_text(json.dumps(receipt, indent=2) + '\n'))
    print(json.dumps({k: receipt[k] for k in ('completed_games', 'truncated_games', 'unhealthy_games',
                                             'elapsed_s', 'data_sha256')}, indent=2))
    return int(receipt['completed_games'] != len(seeds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shard', type=int, required=True)
    args = parser.parse_args()
    return generate_shard(args.config, args.out, args.shard)

if __name__ == '__main__':
    sys.exit(main())
