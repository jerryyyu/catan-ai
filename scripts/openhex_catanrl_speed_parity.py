"""Seeded CatanRL-table games for speed work: full action-trace hashes and timing, one process.

Plays ``candidate`` against three CatanRL seats (``--variant``) on consecutive seeds, rotating
the candidate through all four seats (rotation = seed % 4), and writes one JSON receipt with the
source revision, every game's ``action_trace_sha256`` (all seats' actions), winner, length and
wall seconds, plus the run's wall and CPU seconds (this process and the CatanRL worker).
``--compare A B`` checks that two receipts played the same games with identical traces.

    python scripts/openhex_catanrl_speed_parity.py --candidate ours:heuristic --start 9100000 --games 56 --out runs/x.json
    python scripts/openhex_catanrl_speed_parity.py --compare runs/before.json runs/after.json
"""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from tools.openhex import catanrl  # noqa: E402
from tools.openhex.arena import play_game, source_revision  # noqa: E402


def cpu_seconds() -> float:
    own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime


def play(candidate: str, variant: str, start: int, games: int, max_actions: int = 5000) -> dict:
    opponent = f'{catanrl.SEAT_SPEC}:{variant}'
    rows = []
    started, cpu = time.perf_counter(), cpu_seconds()
    for seed in range(start, start + games):
        row, _ = play_game(seed, seed % 4, [candidate, opponent, opponent, opponent], max_actions)
        rows.append({key: row.get(key) for key in ('seed', 'rotation', 'action_trace_sha256', 'winner_position',
                                                   'actions', 'turns', 'healthy', 'truncated', 'crash', 'seconds')})
        print(json.dumps(rows[-1]), flush=True)
    wall = time.perf_counter() - started
    for worker in list(catanrl._runtimes.values()):  # let the worker exit so its CPU time is counted
        worker.process.stdin.close()
        worker.process.wait()
    return {'candidate': candidate, 'opponent': opponent, 'start': start, 'games': games, 'max_actions': max_actions,
            'source': source_revision(), 'identity': catanrl.identity(catanrl.ROOT / 'runs/external/catanrl', variant),
            'wall_seconds': round(wall, 3), 'cpu_seconds': round(cpu_seconds() - cpu, 3),
            'healthy': sum(bool(r['healthy']) for r in rows), 'truncated': sum(bool(r['truncated']) for r in rows),
            'rows': rows}


def compare(before: dict, after: dict) -> dict:
    key = ('candidate', 'opponent', 'start', 'games', 'max_actions', 'identity')
    if any(before[k] != after[k] for k in key):
        raise SystemExit('the receipts did not play the same declared games')
    same = sum(a['action_trace_sha256'] == b['action_trace_sha256'] and a['winner_position'] == b['winner_position']
               for a, b in zip(before['rows'], after['rows']))
    return {'games': before['games'], 'identical_traces': same, 'all_identical': same == before['games'],
            'wall_ratio': round(before['wall_seconds'] / after['wall_seconds'], 3),
            'cpu_ratio': round(before['cpu_seconds'] / after['cpu_seconds'], 3)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--candidate', default='ours:heuristic')
    parser.add_argument('--variant', default='openhex-v2-tight-batch')
    parser.add_argument('--start', type=int, default=9100000)
    parser.add_argument('--games', type=int, default=4)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('BEFORE', 'AFTER'))
    args = parser.parse_args(argv)
    if args.compare:
        result = compare(*(json.loads(path.read_text()) for path in args.compare))
        print(json.dumps(result))
        if not result['all_identical']:
            raise SystemExit(1)
        return
    receipt = play(args.candidate, args.variant, args.start, args.games)
    if args.out:
        args.out.write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps({k: receipt[k] for k in ('games', 'healthy', 'wall_seconds', 'cpu_seconds')}))


if __name__ == '__main__':
    main()
