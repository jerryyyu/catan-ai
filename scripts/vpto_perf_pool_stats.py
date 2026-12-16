"""Validate the eight-worker probe against the pinned Mini #509 timing and report rates."""
import hashlib
import json
from pathlib import Path
import random
import sys

ORDER = ('stock', 'fast', 'geometry', 'geometry', 'fast', 'stock')
REFERENCE = 'c9b9d86b24bd46b48df8545c748cba9cf58c5963f7e66e970d8fd02d3bd0e811'


SINGLE = ('stock', 'geometry', 'single', 'single', 'geometry', 'stock')


def summarize(workers, order=ORDER):
    if order not in (ORDER, SINGLE):
        raise ValueError('unknown experiment')
    if len(workers) != 8 or any(tuple(r['arm'] for r in w) != order for w in workers):
        raise ValueError('incomplete or reordered passes')
    seconds = []
    last = 0
    for group in zip(*workers, strict=True):
        start = min(r['start'] for r in group)
        if start < last or any(r['stop'] <= r['start'] for r in group):
            raise ValueError('invalid or overlapping passes')
        last = max(r['stop'] for r in group)
        seconds.append((last - start) / 1e9)

    def compare(i, j):
        def totals(arm):
            return [sum(r['stop'] - r['start'] for r in w if r['arm'] == arm) for w in workers]

        a, b = totals(order[i]), totals(order[j])

        def ratio(ids):
            return sum(a[k] for k in ids) / sum(b[k] for k in ids)

        rng = random.Random(173)
        draws = sorted(ratio(rng.choices(range(8), k=8)) for _ in range(10000))
        return dict(rate_ratio=(seconds[i]+seconds[5-i])/(seconds[j]+seconds[5-j]),
                    paired_passes=[seconds[i]/seconds[j], seconds[5-i]/seconds[5-j]],
                    summed_worker_ratio=ratio(range(8)), worker_interval=[draws[250], draws[-251]])

    return dict(order=list(order), seconds=seconds,
                games_s={arm: 64 / (seconds[i] + seconds[5-i]) for i, arm in enumerate(order[:3])},
                **{f'{order[i]}_{order[j]}': compare(i, j) for i, j in [(0, 1), (1, 2), (0, 2)]})


def audit(folder, reference, producer, order=ORDER):
    raw = reference.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE:
        raise ValueError('wrong Mini receipt')
    base, *games, _ = map(json.loads, raw.splitlines())
    workers = []
    pids = set()
    hits = misses = actions = 0
    for j in range(8):
        meta, *phases, end = map(json.loads, (folder / f'{j}.jsonl').read_text().splitlines())
        if (end != {'done': True} or meta['board'] != j or meta['pool'] != 8
                or meta['head'] != producer or meta['pid'] in pids
                or any(meta[k] != base[k] for k in ('backend', 'threads', 'bindings', 'openhex', 'native_setup'))
                or not meta['u158']['accelerate']):
            raise ValueError('worker identity')
        pids.add(meta['pid'])
        for idx, phase in enumerate(phases):
            if phase['phase'] != idx or len(phase['items']) != 4 or phase['cpu'] <= 0:
                raise ValueError('phase')
            tag = 'base' if phase['arm'] == 'stock' else 'fast'
            for r, item in enumerate(phase['items']):
                other = games[4*j+r][tag]
                if any(item[k] != other[k] for k in ('game', 'replay', 'observed', 'calls')):
                    raise ValueError('game divergence')
                actions += item['game']['actions']
                if tag == 'fast' and (item['setup_hits'] != 16*int(r > 0) or item['reuse'] != other['reuse']
                                      or item['road_cache']['hits'] <= 0):
                    raise ValueError('missing reuse')
                if order == SINGLE and tag == 'fast':
                    expected = ['vp'] * 3 + ['vpto']
                    if sorted(item['builds']) != sorted(expected * (1 if phase['arm'] == 'single' else 2)):
                        raise ValueError('planner builds')
                if phase['arm'] in ('geometry', 'single'):
                    h, m = item['geometry']
                    if h <= 0 or m != 1:
                        raise ValueError('geometry scope')
                    hits += h
                    misses += m
                elif 'geometry' in item:
                    raise ValueError('geometry in control')
        workers.append(phases)
    return dict(**summarize(workers, order), hits=hits, misses=misses, actions=actions)


if __name__ == '__main__':
    order = SINGLE if sys.argv[1:2] == ['--single-build'] else ORDER
    folder, reference, producer = sys.argv[2:] if order == SINGLE else sys.argv[1:]
    print(json.dumps(audit(Path(folder), Path(reference), producer, order), indent=2))
