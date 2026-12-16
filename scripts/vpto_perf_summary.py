"""Verify paired scratch records and resample matched boards or complete shards."""
import gzip
import hashlib
import itertools
import json
import math
import random
from pathlib import Path
import sys

if __package__:
    from .vpto_perf_identity import check_replays, check_seats, check_workload, outcomes, screen_slot
else:
    from vpto_perf_identity import check_replays, check_seats, check_workload, outcomes, screen_slot


def interval(pairs, data):
    """Resample wall-time sums, keeping both arms and every rotation together."""
    stride = 1 if data else 4
    units = [tuple(sum(pair[tag]['wall'] for pair in pairs[i:i+stride]) for tag in ('base', 'fast'))
             for i in range(0, len(pairs), stride)]
    if len(units) == 1:
        return None  # Rotations of one board are not independent board samples.
    if data:
        draws = itertools.product(units, repeat=2)
    else:
        rng = random.Random(173)
        draws = (rng.choices(units, k=len(units)) for _ in range(10000))
    ratios = sorted(sum(x for x, _ in draw) / sum(y for _, y in draw) for draw in draws)
    j = int(.025 * len(ratios))
    return [ratios[j], ratios[-1-j]]


def lineup_times(pairs, tag):
    """Game time includes row extraction. Shard writes only enter the overall wall time."""
    result = {}
    for pair in pairs:
        for game in pair[tag]['games']:
            group = result.setdefault(game['lineup'], dict(games=0, rows=0, seconds=0., play_s=0.))
            group['games'] += 1
            group['rows'] += game['rows']
            group['seconds'] += game['total_s']
            group['play_s'] += game['play_s']
    return result


def check_runtime(meta):
    """Both arms must use the declared weights, even if their warmups agree on a wrong release."""
    limits = ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
    if (meta.get('backend') != 'cython' or meta.get('workers') != 1
            or meta.get('threads') != dict.fromkeys(limits, '1')
            or meta.get('native_setup', {}).get('schema') != 'fast-encode-build-v1'):
        raise ValueError('unexpected runtime')
    root = Path(__file__).resolve().parents[1] / 'checkpoints'
    def pin(name):
        return json.loads((root / f'{name}.meta.json').read_text())['npz_sha256']

    expected = pin('u158'), pin('value-t15c'), pin('value_tiles_va_p1')
    for tag in ('base', 'fast'):
        for role in ('vp', 'vpto'):
            rec = meta['bindings'][tag][role]
            if (rec['joint'], rec['value'][0], rec['setup'][0]) != expected:
                raise ValueError(f'wrong checkpoint for {tag} {role}')


def summary(root):
    meta, *pairs, done = map(json.loads, (root / 'pairs.jsonl').read_text().splitlines())
    data = meta['field'] == 'data'
    seeds = meta.get('screen_seeds', 1)
    if type(seeds) is not int or seeds not in (1, 8) or (data and 'screen_seeds' in meta):
        raise ValueError('unexpected seed count')
    n = 2 if data else 4 * seeds
    if meta['field'] not in ('screen', 'data') or done != {'matched': n} or len(pairs) != n:
        raise ValueError('incomplete benchmark')
    reuse = meta.get('contrast') == '502-rotation'
    if ('contrast' in meta and not reuse) or (reuse and (data or 'screen_seeds' not in meta)):
        raise ValueError('unexpected contrast')
    check_runtime(meta)
    for i, pair in enumerate(pairs):
        for tag in ('base', 'fast'):
            item = pair[tag]
            if type(item['wall']) not in (float, int) or not math.isfinite(item['wall']) or item['wall'] <= 0:
                raise ValueError('invalid elapsed time')
            check_seats(item, tag == 'fast', meta['bindings'], reuse=reuse)
            if reuse:
                hits, requests = item['reuse']
                if (type(hits) is not int or type(requests) is not int or not 0 <= hits <= requests
                        or bool(requests) != (tag == 'fast') or (i % 4 == 0 and hits)):
                    raise ValueError('invalid rotation counters')
            if data:
                directory = root / f'{tag}-{i}'
                stem = f'smoke-{i:04d}'
                receipt = json.loads((directory / 'ok' / f'{stem}.json').read_text())
                for ext, field in [('npz', 'arrays'), ('json', 'sidecar'), ('replays.jsonl.gz', 'replay'),
                                   ('games.jsonl.gz', None)]:
                    digest = hashlib.sha256((directory / f'{stem}.{ext}').read_bytes()).hexdigest()
                    if receipt['sha256'][ext] != digest or (field and item[field] != digest):
                        raise ValueError(f'bad {tag} shard {i} {ext}')
                with gzip.open(directory / f'{stem}.games.jsonl.gz', 'rt') as stream:
                    decoded = [json.loads(line) for line in stream]
                expected = [dict(game, replay_sha256=individual[0], skip=None)
                            for game, individual in zip(item['games'], item['individual'], strict=True)]
                if outcomes(decoded) != outcomes(expected):
                    raise ValueError('shard outcomes disagree with benchmark')
                if tag == 'base':
                    baseline = outcomes(decoded)
                elif baseline != outcomes(decoded):
                    raise ValueError('per-game outcome parity failed')
                check_workload(decoded, i)
                check_replays(directory / f'{stem}.replays.jsonl.gz', item['individual'])
                if item['rows'] != receipt['rows'] or item['rows'] != sum(g['rows'] for g in item['games']):
                    raise ValueError('row count mismatch')
            else:
                game = item['game']
                seed, rotation, fast_first = screen_slot(i)
                if (game['seed'], game['rotation']) != (seed, rotation):
                    raise ValueError('unexpected rotation')
                order = ['fast', 'base'] if fast_first else ['base', 'fast']
                if 'screen_seeds' in meta and pair.get('order') != order:
                    raise ValueError('unexpected arm order')
                if not game['healthy'] or any(game['rejected']) or any(game['bridge_errors']):
                    raise ValueError('invalid screen game')
        keys = ('arrays', 'sidecar', 'individual', 'replay', 'rows') if data else ('game', 'replay')
        if any(pair['base'][k] != pair['fast'][k] for k in keys):
            raise ValueError(f'parity failed at {i}')

    def total(sample, tag):
        return sum(p[tag]['wall'] for p in sample)

    games = 8 if data else n
    rows = sum(p['base']['rows'] for p in pairs) if data else None
    result = {'head': meta['head'], 'field': meta['field'], 'games': games, 'rows': rows}
    for tag in ('base', 'fast'):
        seconds = total(pairs, tag)
        result[tag] = dict(wall=seconds, games_s=games / seconds, rows_s=rows / seconds if data else None)
        if data:
            result[tag]['lineups'] = lineup_times(pairs, tag)
    result.update(speedup=total(pairs, 'base') / total(pairs, 'fast'),
                  unit='shard' if data else 'board', units=2 if data else seeds,
                  paired_interval=interval(pairs, data))
    if reuse:
        hits, requests = map(sum, zip(*(p['fast']['reuse'] for p in pairs), strict=True))
        result.update(reused_rows=hits, setup_rows=requests)
    return result


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(json.dumps(summary(Path(name))))
