"""Training-only qualification of the v2 shadow on 256 existing TRAIN boards.

A v2 rollout is never a label for a v1 state merely because its board seed matches.
Compare whole action traces for diagnosis only. No replay attachment or training.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from collections import Counter
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

from scripts.artifact_guard import publish, sha256
from scripts.joint_teacher_probe import BACKEND, Mirror, capture, source_revision
from scripts.openhex_build import verify
from tools.openhex.arena import participant_seed
from tools.openhex import catanrl

FIT = 'd94855695609aa21ded98fdc230decb9a3f8cacf25b6d81029b50505eb9ef4e8'
SEEDS = '7e03ce71d1751bef5de1f8a1d3bf9b994b87f4d7bf216076e5f01859ea51a481'
SIZE = 256


def pinned(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'changed input {path}')
    return json.loads(raw)


def select(fit, cache):
    train = [s for k, s in fit['roles']['train'] if k == 'greedy-4']
    if train != [o['seed'] for o in cache['outcomes'] if o['seed'] % 20 != 19]:
        raise ValueError('wrong training shard')
    seeds = [s for s in train if s != 11608192][:SIZE]
    if (len(set(seeds)) != SIZE or set(seeds).intersection(s for _, s in fit['roles']['dev'])
            or hashlib.sha256(json.dumps(seeds).encode()).hexdigest() != SEEDS):
        raise ValueError('incorrect pilot seeds')
    return seeds


def inputs(root):
    fit = pinned(root/'fit.json', FIT)
    cfg = fit['config']
    cache = pinned(root/'cache.json', cfg['seal_sha256']['greedy-4'])
    digest = cfg['source_sha256']['greedy-4']
    shard = pinned(root/'shard.json', digest)
    if cache['input_sha256'] != digest or shard['openhex'] != verify():
        raise ValueError('archive mismatch')
    games = {g['seed']: g for g in shard['games']}
    selected = {s: games[s] for s in select(fit, cache)}
    if any(not g['exported'] or not g['healthy'] or g['truncated'] or g['native_fallbacks']
           for g in selected.values()):
        raise ValueError('invalid training example')
    return selected, shard['comparator']


def block(folder, seeds):
    # Reuse both frozen networks, but close every seat and its virtual clock per game.
    with ExitStack() as stack:
        mirror = Mirror(stack)
        if mirror.stock.identity != mirror.shadow.identity:
            raise ValueError('different shadow teacher')
        files = {}
        for seed in seeds:
            try:
                files[seed] = capture(folder/f'{seed}.json', seed, mirror, participant_seed(seed, 0, 0))
            except Exception as exc:
                write(folder/f'{seed}.failed.json', dict(seed=seed, error=type(exc).__name__))
                raise
        return files


def compare(data, old):
    outcome = data['outcome']
    if (data['seed'] != old['seed'] or data['seat_base'] != participant_seed(old['seed'], 0, 0)
            or data['truncated'] or data['use'] != 'training-only'
            or data['coverage']['policy_wire']['labels'] != data['counts']['policy']):
        raise ValueError('invalid game')
    same = data['action_trace_sha256'] == old['action_trace_sha256']
    if same and (data['colors'].index(outcome['winner']) != old['winner_position']
                 or any(old[k] != outcome[k] for k in ('actions', 'turns'))):
        raise ValueError('identical trace with different outcome')
    return same


def write(path, record):
    publish(path, lambda p: p.write_text(json.dumps(record, allow_nan=False)))


def run(root, folder, workers):
    start = time.monotonic()
    games, original = inputs(root)
    seeds = list(games)
    rev = source_revision()
    flags = {k: os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                                            'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}
    if (BACKEND != 'cython' or rev['dirty'] or not rev['head'] or not 1 <= workers <= 32
            or set(flags.values()) != {'1'} or os.environ.get('PYTHONHASHSEED') != '0'):
        raise ValueError('requires clean Cython and single-thread workers')
    teacher = catanrl.identity(catanrl.ROOT/'runs/external/catanrl', 'openhex-v2')
    if teacher['checkpoint_sha256'] != original['checkpoint_sha256']:
        raise ValueError('unexpected teacher checkpoint')
    folder.mkdir()
    meta = dict(use='training-only', role='shadow-qualification', workers=workers, flags=flags,
                revision=rev, backend=BACKEND, teacher=teacher, archive_variant=original['variant'],
                openhex=verify(), fit=FIT, seeds=seeds, rotation=0)
    write(folder/'start.json', meta)
    counts = Counter()
    files, matches = {}, []
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs = [pool.submit(block, folder, seeds[i:i+8]) for i in range(0, SIZE, 8)]
        try:
            for job in jobs:
                for seed, digest in job.result().items():
                    path = folder/f'{seed}.json'
                    data = pinned(path, digest)
                    if data['revision'] != rev or data['teacher'] != teacher or data['backend'] != BACKEND:
                        raise ValueError('worker identity drift')
                    if compare(data, games[seed]):
                        matches.append(seed)
                    counts.update(data['counts'])
                    counts.update(data['coverage']['policy_wire'])
                    counts['bytes'] += path.stat().st_size
                    files[path.name] = digest
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    if (list(files) != [f'{s}.json' for s in seeds] or inputs(root) != (games, original)
            or any(sha256(folder/name) != digest for name, digest in files.items()) or source_revision() != rev):
        raise ValueError('incomplete pilot or changed inputs')
    write(folder/'DONE.json', dict(**meta, files=files, counts=counts, matching_traces=matches,
                                   truncated=0, seconds=time.monotonic()-start))


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
