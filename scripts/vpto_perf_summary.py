"""Verify paired scratch records and resample whole matched units (four rotations or two shards)."""
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import sys

if __package__:
    from .vpto_perf_identity import check_replays, check_seats, check_workload, outcomes
else:
    from vpto_perf_identity import check_replays, check_seats, check_workload, outcomes


def summary(root):
    meta, *pairs, done = map(json.loads, (root / 'pairs.jsonl').read_text().splitlines())
    data = meta['field'] == 'data'
    n = 2 if data else 4
    if meta['field'] not in ('screen', 'data') or done != {'matched': n} or len(pairs) != n:
        raise ValueError('incomplete benchmark')
    for i, pair in enumerate(pairs):
        for tag in ('base', 'fast'):
            item = pair[tag]
            check_seats(item, tag == 'fast', meta['bindings'])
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
            elif (item['game']['seed'], item['game']['rotation']) != (21500000, i):
                raise ValueError('unexpected rotation')
        keys = ('arrays', 'sidecar', 'individual', 'replay', 'rows') if data else ('game', 'replay')
        if any(pair['base'][k] != pair['fast'][k] for k in keys):
            raise ValueError(f'parity failed at {i}')

    def total(sample, tag):
        return sum(p[tag]['wall'] for p in sample)

    games = 8 if data else 4
    rows = sum(p['base']['rows'] for p in pairs) if data else None
    result = {'head': meta['head'], 'field': meta['field'], 'games': games, 'rows': rows}
    for tag in ('base', 'fast'):
        seconds = total(pairs, tag)
        result[tag] = dict(wall=seconds, games_s=games / seconds, rows_s=rows / seconds if data else None)
    ratios = sorted(total(s, 'base') / total(s, 'fast') for s in itertools.product(pairs, repeat=n))
    j = int(.025 * len(ratios))
    result.update(speedup=total(pairs, 'base') / total(pairs, 'fast'), paired_interval=[ratios[j], ratios[-1-j]])
    return result


if __name__ == '__main__':
    for name in sys.argv[1:]:
        print(json.dumps(summary(Path(name))))
