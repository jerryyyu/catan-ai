"""Read-only #329 audit. Supply independent SHA256 pins for start.json and DONE.json."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import NormalDist, stdev
import sys

from scripts import joint_plan_panel as p

PRODUCER = 'd1bbe2b15e6181b8e743234cecc777937bf20068'


def read(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f'digest mismatch: {path.name}')
    return json.loads(raw)


def check_manifest(meta):
    flags = dict(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1',
                 MKL_NUM_THREADS='1', CATAN_TILES_ACCEL='1', PYTHONHASHSEED='0')
    expected = dict(declaration_sha256=p.declaration(), polish_meta=p.META, flags=flags, design=p.DESIGN,
                    power=p.check_design(p.DESIGN), source=dict(head=PRODUCER, dirty=False), workers=8,
                    backend='cython', release=list(p.RELEASES[p.PRIMARY]), polish=p.WEIGHTS)
    binaries = meta['binaries']
    if (any(meta[k] != v for k, v in expected.items())
            or binaries['engine_backend'] != sha256(b'cython').hexdigest()
            or not {'engine_binary', 'scoring_binary', 'tiles_binary'} <= binaries.keys()
            or any(len(h) != 64 or len(bytes.fromhex(h)) != 32 for h in [meta['parameters'], *binaries.values()])):
        raise ValueError('unexpected producer or runtime')


def check_fork(fork):
    groups, moves = fork['groups'], fork['moves']
    unique = fork['unique']
    outcomes = [fork['outcomes'][arm] for arm in p.ARMS]
    if (len(groups) != 3 or len(moves) != 3 or not all(isinstance(m, str) and m for m in moves)
            or type(unique) is not int or not 2 <= len(set(groups)) <= unique <= 3):
        raise ValueError('invalid fork counts')
    for i, group in enumerate(groups):
        if (type(group) is not int or group != groups.index(group) or moves[group] != moves[i]
                or (unique == len(set(groups)) and outcomes[group] != outcomes[i])):
            raise ValueError('inconsistent first moves or reused outcome')


def audit(folder, start_pin, done_pin):
    start = read(folder/'start.json', start_pin)
    check_manifest(start)
    done = read(folder/'DONE.json', done_pin)
    result, files, seconds = (done.pop(k) for k in ('result', 'files', 'seconds'))
    if done != start or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('changed manifest or invalid duration')
    seeds = range(p.DESIGN['start'], p.DESIGN['start'] + 1024)
    if set(files) != {f'{seed}.json' for seed in seeds}:
        raise ValueError('wrong board inventory')
    rows = []
    for seed in seeds:
        name = f'{seed}.json'
        row = read(folder/name, files[name])
        if not math.isfinite(row['seconds']) or row['seconds'] <= 0:
            raise ValueError('invalid board duration')
        for fork in row['forks']:
            if fork is not None:
                check_fork(fork)
        rows.append(row)
    if p.summary(rows) != result:
        raise ValueError('summary mismatch')

    # Independent tally. Preserve board pairing, including four zeroes on a no-fork board.
    counts = {}
    for a, b in p.PAIRS:
        by_board = []
        won = lost = 0
        for row in rows:
            delta = 0
            for seat, fork in enumerate(row['forks']):
                if fork is None:
                    continue
                outcomes = fork['outcomes']
                sign = (outcomes[a]['winner'] == seat) - (outcomes[b]['winner'] == seat)
                won += sign > 0
                lost += sign < 0
                delta += sign
            by_board.append(delta / 4)
        lift = (won-lost) / 4096
        lower = max(-1., lift - NormalDist().inv_cdf(1-.05/3) * max(.25, stdev(by_board)) / 32)
        key = f'{a}-{b}'
        if result['tests'][key] != dict(lift=lift, lcb=lower, passed=lift >= .01 and lower > 0):
            raise ValueError('independent contrast mismatch')
        counts[key] = dict(only_a=won, only_b=lost, tied_forks=result['forks']-won-lost)
    return dict(eligibility="actor win or own actions phase ready for handoff", result=result, discordant=counts, no_fork_seats=4096-result['forks'],
                boards_with_forks=sum(any(row['forks']) for row in rows))


if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]), *sys.argv[2:]), indent=2))
