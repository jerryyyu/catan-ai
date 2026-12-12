"""Paired, alternating-order replay extraction costs on the first sealed training shards."""

import argparse
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import random
import resource
import time
from zipfile import ZipFile

from catan_ai.engine import BACKEND
from scripts.artifact_guard import publish, refuse_existing, sha256 as file_hash
from scripts.joint_cache import T13_SHA, continuation_games, fold, records
from tools.openhex.arena import source_revision

REFERENCE = '007e3686c087b3908f6e082dd374076cd3a2c3fe'


def run(root, out, board_cache=False, static=False, owned=False):
    if owned and not static:
        raise ValueError('compare owned view against static reconstruction')
    if static and not board_cache:
        raise ValueError("compare static reconstruction against the board cache")
    refuse_existing(out)
    revision = source_revision()
    if revision['dirty'] or BACKEND != 'cython':
        raise ValueError('clean Cython checkout required')
    report = dict(revision=revision, backend=BACKEND, reference=REFERENCE, seed=172, count=16, sources={},
                  board_cache=board_cache, minimum_cpu_speedup=1.10 if board_cache else None)
    start = time.monotonic()
    if static:
        report.update(static=True, count=24, minimum_cpu_speedup=1.15)
    if owned:
        report.update(owned=True, count=32, minimum_cpu_speedup=1.10)
    for src in (('greedy',) if static else ('t13', 'greedy')):
        cache = root / 'cache' / f'{src}-0'
        done = json.loads((cache / 'DONE.json').read_bytes())
        seal = root / src / ('DONE.json' if src == 't13' else 'shard-00000.receipt.json')
        if (done['archive_sha256'] != file_hash(cache / 'games.zip') or done['input_sha256'] != file_hash(seal)
                or done['revision'] != dict(head=REFERENCE, dirty=False) or done['source'] != src
                or done['split'] != 'train' or done['index'] != 0 or (src == 't13' and file_hash(seal) != T13_SHA)):
            raise ValueError('incorrect control archive')
        it = records(root / src, 'train', 0) if src == 't13' else continuation_games(root / src, 0)
        rows = []
        with ZipFile(cache / 'games.zip') as archive:
            for i, game in enumerate(islice(it, report['count'])):
                raw = archive.read(str(game['seed']))
                row = dict(seed=game['seed'], sha256=sha256(raw).hexdigest())
                for fast in (bool(i % 2), not bool(i % 2)):
                    began = time.perf_counter()
                    cpu = time.process_time()
                    info, packed = fold((src, game), fast=fast or board_cache, board_cache=static or (fast and board_cache),
                                        static=owned or (fast and static), owned=fast and owned)
                    row['fast' if fast else 'control'] = time.perf_counter() - began
                    row['fast_cpu' if fast else 'control_cpu'] = time.process_time() - cpu
                    if packed != raw or info != done['outcomes'][i]:
                        raise ValueError(f"changed training data {src} {game['seed']}")
                    row.update(info)
                rows.append(row)
        if len(rows) != report['count']:
            raise ValueError('incomplete sample')

        def ratio(sample):
            return sum(r['control'] for r in sample) / sum(r['fast'] for r in sample)

        rng = random.Random(report['seed'])
        boot = sorted(ratio(rng.choices(rows, k=len(rows))) for _ in range(2000))
        report['sources'][src] = dict(rows=rows, speedup=ratio(rows), ci95=[boot[49], boot[1949]],
                                      archive=done['archive_sha256'], truncated=0)
        if board_cache:
            def cpu_ratio(sample):
                return sum(r['control_cpu'] for r in sample) / sum(r['fast_cpu'] for r in sample)

            rng = random.Random(report['seed'])
            cpu_boot = sorted(cpu_ratio(rng.choices(rows, k=len(rows))) for _ in range(2000))
            report['sources'][src].update(cpu_speedup=cpu_ratio(rows), cpu_ci95=[cpu_boot[49], cpu_boot[1949]],
                                          passed=cpu_boot[49] > report['minimum_cpu_speedup'])
        print(src, ratio(rows), boot[49], boot[1949], flush=True)
    if source_revision() != revision:
        raise ValueError('source changed')
    report.update(elapsed_s=time.monotonic()-start, max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    publish(out, lambda p: p.write_text(json.dumps(report, allow_nan=False)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--board-cache', action='store_true')
    parser.add_argument('--static', action='store_true')
    parser.add_argument('--owned', action='store_true')
    run(**vars(parser.parse_args()))
