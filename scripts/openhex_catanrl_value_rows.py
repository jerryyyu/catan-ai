"""Stream a sealed catanrl replay corpus into value-training NPZ shards."""

import argparse
import concurrent.futures
from functools import partial
import gzip
import hashlib
from inspect import getsource
from itertools import islice
import json
import multiprocessing
from random import Random
from pathlib import Path
import subprocess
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
from scripts.openhex_catanrl_corpus import MILESTONE_SPLIT, corpus_usage, verify_shard  # noqa: E402
from scripts.openhex_replay_rows import game_rows, write_shard  # noqa: E402
from scripts.train_value_v2 import iter_shards  # noqa: E402
from tools.openhex.arena import resolve_workers, source_revision  # noqa: E402
from tools.openhex.fast_state_copy import TYPED_COPY, fast_engine_type  # noqa: E402

SEAT_BOTS = {f'greedy-seat-{seat}': seat for seat in range(4)}
PREFIX_CACHE_SOURCE = '0f45203926e31ec0c7d797472d9184506e799842'
ORIGINAL_PRODUCER = ROOT / 'experiments/openhex-catanrl-selfplay-500k-v1.json'
ORIGINAL_RESERVED_SEEDS = (11_000_000, 510_000)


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


def reuse_train_prefix(cache, pending, out, manifest, shard_games, turns_per_game, fast_copy, source):
    """Reuse complete training shards from the pinned, verified early export."""
    corpus = cache / 'corpus'
    data = cache / 'value'
    early_sha = sha256(corpus / 'DONE.json')
    done_sha = sha256(data / 'DONE.json')
    early = json.loads((corpus / 'DONE.json').read_bytes())
    done = json.loads((data / 'DONE.json').read_bytes())
    index = corpus / 'games.jsonl'
    size = early['split']['train'][1]
    if (not fast_copy or turns_per_game != 2 or not 0 < size <= manifest['split']['train'][1]
            or size % shard_games or early['split']['train'] != [0, size]
            or early.get('selection_kind') != 'early-training-prefix'
            or manifest.get('selection_kind') != 'early-training-prefix'
            or early['config_sha256'] != manifest['config_sha256']
            or early['identity'] != manifest['identity']
            or early['index_sha256'] != sha256(index)
            or done['kind'] != 'openhex-catanrl-value-shards-v1'
            or done['corpus_sha256'] != early_sha or done['openhex'] != manifest['identity']['openhex']
            or done['source'] != {'head': PREFIX_CACHE_SOURCE, 'dirty': False}
            or done.get('state_copy') != TYPED_COPY
            or done['config'] != {'split': early['split'], 'shard_games': shard_games, 'point': 'end_turn',
                                  'stride': 1, 'turns_per_game': turns_per_game}):
        raise ValueError('cached training prefix differs from the declared replay fold')
    delta = subprocess.run(
        ['git', 'diff', '--quiet', PREFIX_CACHE_SOURCE, source['head'], '--',
         'src/catan_ai', 'tools/openhex', 'scripts/openhex_replay_rows.py', 'scripts/train_value_v2.py'],
        cwd=ROOT, check=False,
    )
    if delta.returncode:
        raise ValueError('the engine or feature encoder changed since the cached replay fold')
    # These functions share this file with the cache reader, so the file-level
    # diff cannot distinguish a change to the fold from a change to verification.
    fold_pins = {
        sampled_turns: '27c1ee72b9d1750fae877664e7b369df6ecfd330b56002d72681296aa9901eb3',
        fold_job: '9e9e9216ba8ac0b05c1ae2f2c8813942afb6ad40045101bbc5a39a4dd69a5cbb',
    }
    for function, expected in fold_pins.items():
        if hashlib.sha256(getsource(function).rstrip().encode()).hexdigest() != expected:
            raise ValueError(f'{function.__name__} changed since the cached replay fold')

    hashes = {}
    rows = 0
    checked = {}
    with index.open('rb') as records:
        for number, arrays in enumerate(iter_shards(data, 'train', checked)):
            stem = f'train-{number:04d}'
            batch = list(islice(pending, shard_games))
            if len(batch) != shard_games or any(record != json.loads(records.readline()) for record, _ in batch):
                raise ValueError(f'{stem}: cached game prefix differs from the verified milestone')
            sidecar = (data / f'{stem}.json').read_bytes()
            meta = json.loads(sidecar)
            hashes[stem] = done['shards'][stem]
            if (meta['npz_sha256'] != hashes[stem]
                    or meta['source_sha256'] != {str(r['index']): r['sha256'] for r, _ in batch}
                    or meta['game_ids'] != {str(r['index']): r['id'] for r, _ in batch}
                    or arrays['x'].shape != (shard_games * 4 * turns_per_game, 1324)
                    or np.any(np.bincount(arrays['game'] - number * shard_games,
                                         minlength=shard_games) != 4 * turns_per_game)):
                raise ValueError(f'{stem}: cached features or source receipt differ')
            features = (data / f'{stem}.npz').read_bytes()
            if hashlib.sha256(features).hexdigest() != hashes[stem]:
                raise ValueError(f'{stem}: cached bytes changed during reuse')
            publish(out / f'{stem}.npz', lambda path, raw=features: path.write_bytes(raw))
            publish(out / f'{stem}.json', lambda path, raw=sidecar: path.write_bytes(raw))
            rows += len(arrays['y'])
    if (len(hashes) * shard_games != size or rows != done['rows']['train']
            or sha256(index) != early['index_sha256'] or sha256(corpus / 'DONE.json') != early_sha
            or sha256(data / 'DONE.json') != done_sha):
        raise ValueError('the cached prefix was incomplete or changed during reuse')
    return size, hashes, rows, {'games': size, 'corpus_sha256': early_sha, 'export_sha256': done_sha,
                                'source': done['source'], 'train_arrays_sha256': checked['arrays_sha256']}


def run_split(pool, pending, out, name, interval, shard_games, workers, turns_per_game, fast_copy, start_at=0):
    low, size = interval
    parallel_games = (size - start_at + shard_games - 1) // shard_games < workers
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

    for start in range(start_at, size, shard_games):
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


def original_export_split(manifest, manifest_sha, receipt_bytes):
    milestone_start, milestone_games = MILESTONE_SPLIT
    _, train_end = manifest['split']['train']
    roles = {
        'train': [[0, milestone_start], [milestone_start + milestone_games, train_end - milestone_start - milestone_games]],
        'milestone_validation': [milestone_start, milestone_games],
        'final_test': manifest['split']['test'],
    }
    receipt = json.loads(receipt_bytes)
    if (receipt['kind'] != 'openhex-catanrl-original-corpus-splits-v1'
            or receipt['done_sha256'] != manifest_sha
            or receipt['index_sha256'] != manifest['index_sha256']
            or receipt['config_sha256'] != manifest['config_sha256']
            or receipt['producer'] != manifest['identity']
            or receipt['selected'] != manifest['selected'] or receipt['roles'] != roles):
        raise ValueError('the split receipt does not match the original corpus and milestone exclusion')
    train_end -= milestone_games
    return {'train': [0, train_end], 'test': [train_end, roles['final_test'][1]]}


def omit_milestone(pending):
    start, count = MILESTONE_SPLIT
    for record, raw in pending:
        index = record['index']
        if start <= index < start + count:
            continue
        if index >= start + count:
            record = dict(record, index=index - count)
        yield record, raw


def convert(corpus, shards, out, *, workers, shard_games, turns_per_game=None, fast_copy=False,
            reuse_prefix=None, original_splits=None):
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
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    snapshot = manifest.get('selection_kind') == 'early-training-prefix'
    original_full = not snapshot and manifest['config_sha256'] == sha256(ORIGINAL_PRODUCER)
    first, count = manifest['config']['seeds']
    original_first, original_count = ORIGINAL_RESERVED_SEEDS
    overlaps_original = first < original_first + original_count and original_first < first + count
    if not snapshot and overlaps_original and not original_full:
        raise ValueError('full corpus overlaps the reserved original producer seeds without its pinned declaration')
    if original_full:
        declared = json.loads(ORIGINAL_PRODUCER.read_bytes())
        train = declared['selection']['train_completed_games']
        if (manifest['config'] != declared or manifest['selected'] != declared['completed_games_target']
                or split != {'train': [0, train], 'test': [train, declared['selection']['held_out_completed_games']]}):
            raise ValueError('the original full corpus must match its declared game counts')
    if original_full and original_splits is None:
        raise ValueError('the full original producer export requires --original-splits')
    if original_splits is not None and not original_full:
        raise ValueError('--original-splits applies only to the full original producer')
    pending = jobs(corpus, shards, manifest)
    split_receipt = None
    if original_full:
        split_receipt = original_splits.read_bytes()
        split = original_export_split(manifest, manifest_sha, split_receipt)
        pending = omit_milestone(pending)
    out.mkdir(parents=True, exist_ok=False)
    written, counts = {}, {}
    reused = None
    prefix_games = prefix_rows = 0
    if reuse_prefix is not None:
        prefix_games, cached, prefix_rows, reused = reuse_train_prefix(
            reuse_prefix, pending, out, manifest, shard_games, turns_per_game, fast_copy, source,
        )
        written.update(cached)
    with (single_thread_blas(workers),
          concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool):
        for name in ('train', 'test'):
            hashes, counts[name] = run_split(pool, pending, out, name, split[name], shard_games, workers,
                                              turns_per_game, fast_copy,
                                              start_at=prefix_games if name == 'train' else 0)
            written.update(hashes)
    counts['train'] += prefix_rows
    if (next(pending, None) is not None or source_revision() != source or verify() != engine
            or manifest_path.read_bytes() != manifest_bytes or sha256(corpus / 'games.jsonl') != manifest['index_sha256']
            or (original_splits is not None and original_splits.read_bytes() != split_receipt)):
        raise ValueError('the corpus or converter identity changed during conversion')
    done = {'kind': 'openhex-catanrl-value-shards-v1', 'source': source, 'openhex': engine,
            'corpus_sha256': manifest_sha, 'corpus_usage': corpus_usage(manifest),
            'rows': counts, 'shards': written,
            'config': {'split': split, 'shard_games': shard_games, 'point': 'end_turn', 'stride': 1},
            'elapsed_s': perf_counter() - started}
    if turns_per_game is not None:
        done['config']['turns_per_game'] = turns_per_game
    if fast_copy:
        done['state_copy'] = TYPED_COPY
    if reused is not None:
        done['reused_train_prefix'] = reused
    if split_receipt is not None:
        done['corpus_usage'].update(original_split_receipt_sha256=hashlib.sha256(split_receipt).hexdigest(),
                                    excluded_milestone_interval=list(MILESTONE_SPLIT))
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
    parser.add_argument('--original-splits', type=Path, help='verified final split receipt for the original 500k producer')
    parser.add_argument('--reuse-prefix', type=Path, help='reuse checked train shards under a cache root')
    args = parser.parse_args()
    done = convert(args.corpus, args.shards, args.out, workers=args.workers, shard_games=args.shard_games,
                   turns_per_game=args.turns_per_game, fast_copy=args.fast_state_copy,
                   reuse_prefix=args.reuse_prefix, original_splits=args.original_splits)
    print(json.dumps({'rows': done['rows'], 'elapsed_s': done['elapsed_s']}, indent=2))


if __name__ == '__main__':
    main()
