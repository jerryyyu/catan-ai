"""Stream a sealed catanrl replay corpus into value-training NPZ shards."""

import argparse
import concurrent.futures
from functools import partial
import gzip
import hashlib
from itertools import islice
import json
import multiprocessing
from random import Random
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai.engine import BACKEND  # noqa: E402
from scripts._worker_env import single_thread_blas  # noqa: E402
from scripts.artifact_guard import publish, sha256  # noqa: E402
from scripts.openhex_build import verify  # noqa: E402
from scripts.openhex_catanrl_corpus import corpus_usage, verify_shard  # noqa: E402
from scripts.openhex_replay_rows import game_rows, write_shard  # noqa: E402
from tools.openhex.arena import resolve_workers, source_revision  # noqa: E402
from tools.openhex.fast_state_copy import TYPED_COPY, fast_engine_type  # noqa: E402

SEAT_BOTS = {f'greedy-seat-{seat}': seat for seat in range(4)}


def sampled_turns(replay, count):
    turns = [event['turnNumber'] for event in replay['events'] if event['type'] == 'turnEnded']
    return set(Random(replay['seed']).sample(turns, min(count, len(turns))))


def fold_job(job, turns_per_game=None, fast_copy=False):
    record, raw = job
    replay = json.loads(raw)
    selected = sampled_turns(replay, turns_per_game) if turns_per_game is not None else None
    factory = fast_engine_type() if fast_copy else None
    rows, stats = game_rows(replay, keep_turns=selected, engine_factory=factory)
    if selected is not None and {row[0] for row in rows} != selected:
        raise ValueError(f'{record["id"]}: sampled turns differ from the verified replay')
    turns = stats['turns_ended']
    if not turns or len(rows) != 4 * turns or sum(row[-1] for row in rows) != turns:
        raise ValueError(f'{record["id"]}: a fold lost a seat, turn, or winner label')
    ids = {p['color']: p['botId'] for p in replay['players']}
    return {'index': record['index'], 'id': record['id'], 'sha256': record['sha256'], 'skip': None,
            'rows': [(turn, seat, ids[color], np.asarray(x, dtype=np.float16), y) for turn, seat, color, x, y in rows]}


def jobs(corpus, shards, manifest):
    index_path = corpus / 'games.jsonl'
    config = manifest['config']
    target = manifest['selected']
    train = manifest['split']['train'][1]
    remaining = target
    if sha256(index_path) != manifest['index_sha256']:
        raise ValueError('corpus index bytes differ from the manifest')
    with index_path.open('rb') as index:
        for number, shard in enumerate(manifest['shards']):
            if number != shard['shard'] or not remaining:
                raise ValueError('unexpected shard order in the corpus manifest')
            raw_path = shards / f"shard-{number:05d}.jsonl.gz"
            receipt, eligible, digest = verify_shard(shards, number, config, manifest['config_sha256'])
            identity = {k: receipt[k] for k in ('source', 'comparator', 'openhex', 'engine_backend')}
            if (digest != shard['receipt_sha256'] or receipt['data_sha256'] != shard['data_sha256']
                    or identity != manifest['identity']):
                raise ValueError(f'shard {number}: receipt or producer differs from the corpus manifest')
            with gzip.open(raw_path, 'rb') as stream:
                for expected in eligible[:remaining]:
                    pos = target - remaining
                    record = json.loads(index.readline())
                    if record != dict(expected, index=pos, split='train' if pos < train else 'test'):
                        raise ValueError(f'game index {pos}: selection differs from the declared seed order')
                    raw = stream.readline()
                    if hashlib.sha256(raw).hexdigest() != record['sha256']:
                        raise ValueError(f'game index {pos}: selected replay bytes changed')
                    remaining -= 1
                    yield record, raw
        if index.readline() or remaining:
            raise ValueError('corpus index is incomplete or has surplus games')


def value_shard(out, split, number, first, batch, turns_per_game, fast_copy):
    # Fold and compress in the same worker. The parent receives only the
    # sidecar counts and hash, so feature arrays never cross the process pipe.
    results = [fold_job(job, turns_per_game, fast_copy) for job in batch]
    return write_value_shard(out, split, number, first, results)


def write_value_shard(out, split, number, first, results):
    block = (first, first + len(results) - 1)
    sidecar = write_shard(np, out, split, number, block, results, SEAT_BOTS, compressed=True)
    return f'{split}-{number:04d}', sidecar['npz_sha256'], sidecar['rows']


def run_split(pool, pending, out, name, interval, shard_games, workers, turns_per_game, fast_copy):
    low, size = interval
    parallel_games = (size + shard_games - 1) // shard_games < workers
    fold_single = partial(fold_job, turns_per_game=turns_per_game, fast_copy=fast_copy)
    running = set()
    written = {}
    rows = 0

    def collect(mode):
        nonlocal rows
        finished, waiting = concurrent.futures.wait(running, return_when=mode)
        for future in finished:
            shard, digest, count = future.result()
            written[shard] = digest
            rows += count
        return waiting

    for start in range(0, size, shard_games):
        count = min(shard_games, size - start)
        batch = list(islice(pending, count))
        if len(batch) != count or any(record['split'] != name for record, _ in batch):
            raise ValueError(f'{name}: missing or cross-split replay inventory')
        number = start // shard_games
        if parallel_games:
            # A split with fewer shards than workers can use parallel game folds.
            shard, digest, count = write_value_shard(out, name, number, low + start, list(pool.map(fold_single, batch)))
            written[shard] = digest
            rows += count
        else:
            running.add(pool.submit(value_shard, out, name, number, low + start, batch, turns_per_game, fast_copy))
            if len(running) == workers:
                running = collect(concurrent.futures.FIRST_COMPLETED)
    collect(concurrent.futures.ALL_COMPLETED)
    return dict(sorted(written.items())), rows


def convert(corpus, shards, out, *, workers, shard_games, turns_per_game=None, fast_copy=False):
    started = perf_counter()
    manifest_path = corpus / 'DONE.json'
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    source = source_revision()
    if manifest['kind'] != 'openhex-catanrl-corpus-v1' or BACKEND != 'cython' or source['dirty']:
        raise ValueError('a sealed replay corpus and a clean Cython producer are required')
    engine = verify()
    if engine != manifest['identity']['openhex']:
        raise ValueError('replay engine differs from the sealed corpus')
    if fast_copy:
        fast_engine_type()
    split = manifest['split']
    if (split['train'][0] != 0 or split['test'][0] != split['train'][1]
            or sum(interval[1] for interval in split.values()) != manifest['selected']
            or not 1 <= shard_games <= 128 or workers < 1
            or (turns_per_game is not None and turns_per_game < 1)):
        raise ValueError('invalid split or conversion parameters')
    out.mkdir(parents=True, exist_ok=False)
    pending = jobs(corpus, shards, manifest)
    written, counts = {}, {}
    with (single_thread_blas(workers),
          concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool):
        for name in ('train', 'test'):
            hashes, counts[name] = run_split(pool, pending, out, name, split[name], shard_games, workers,
                                              turns_per_game, fast_copy)
            written.update(hashes)
    if (next(pending, None) is not None or source_revision() != source or verify() != engine
            or manifest_path.read_bytes() != manifest_bytes or sha256(corpus / 'games.jsonl') != manifest['index_sha256']):
        raise ValueError('the corpus or converter identity changed during conversion')
    done = {'kind': 'openhex-catanrl-value-shards-v1', 'source': source, 'openhex': engine,
            'corpus_sha256': hashlib.sha256(manifest_bytes).hexdigest(), 'corpus_usage': corpus_usage(manifest),
            'rows': counts, 'shards': written,
            'config': {'split': split, 'shard_games': shard_games, 'point': 'end_turn', 'stride': 1},
            'elapsed_s': perf_counter() - started}
    if turns_per_game is not None:
        done['config']['turns_per_game'] = turns_per_game
    if fast_copy:
        done['state_copy'] = TYPED_COPY
    done['arrays_sha256'] = hashlib.sha256(''.join(written[k] for k in sorted(written)).encode()).hexdigest()
    publish(out / 'DONE.json', lambda path: path.write_text(json.dumps(done, indent=2) + '\n'))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--shards', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=resolve_workers, default=4)
    parser.add_argument('--shard-games', type=int, default=64)
    parser.add_argument('--turns-per-game', type=int, help='encode only this many seeded turn-end snapshots per game')
    parser.add_argument('--fast-state-copy', action='store_true', help='use the pinned typed replay state copy')
    args = parser.parse_args()
    done = convert(args.corpus, args.shards, args.out, workers=args.workers, shard_games=args.shard_games,
                   turns_per_game=args.turns_per_game, fast_copy=args.fast_state_copy)
    print(json.dumps({'rows': done['rows'], 'elapsed_s': done['elapsed_s']}, indent=2))


if __name__ == '__main__':
    main()
