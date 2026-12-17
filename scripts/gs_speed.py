"""GoodSettler seat speed and action parity on the OpenHex arena table (one process, no receipt).

    uv run --group native --with numpy python scripts/gs_speed.py --first 18290000 --games 50 --out runs/gs-speed/x.json
    # add --profile DIR for cProfile of the arena process (arena.pstats) and of the GoodSettler worker (worker.pstats)

Plays ``--games`` seeds at rotation 0 through ``tools.openhex.arena.play_game`` with four GoodSettler ``uniform``
seats (or ``--fourth SPEC`` in turn-order position 0 and three GoodSettler seats). Writes per game the SHA-256 of the
table's full action log (every seat's submitted actions, in order) and of the GoodSettler seats' actions alone, the
game's seconds and every GoodSettler poll (bridge round trip) and upstream (worker compute) time. Two output files
with the same seeds compare for action parity with ``--compare A B``.
"""
from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import os
from pathlib import Path
import pstats
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

GS = 'plugin:tools.openhex.goodsettler:make:uniform'


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def profile_worker(path: Path):
    """Run the GoodSettler worker under cProfile (written when its stdin closes)."""
    from tools.openhex import goodsettler
    popen = goodsettler.subprocess.Popen

    def wrapped(args, **kw):
        args = list(args)
        if '-u' not in args:
            return popen(args, **kw)
        i = args.index('-u') + 1
        # a copy outside tools/openhex, so the worker's `goodsettler` import is not shadowed by our bridge module
        script = path.with_name('goodsettler_worker.py')
        script.write_bytes(Path(args[i]).read_bytes())
        return popen(args[:i] + ['-m', 'cProfile', '-o', str(path), script] + args[i + 1:], **kw)
    goodsettler.subprocess.Popen = wrapped

    def close(self):
        if self.owner == os.getpid() and self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
    goodsettler.Worker.close = close


def run(first: int, games: int, fourth: str | None) -> dict:
    from tools.openhex import arena
    specs = [fourth or GS, GS, GS, GS]
    rows = []
    started = time.perf_counter()
    for seed in range(first, first + games):
        captured = {}

        def capture(table, captured=captured):
            captured['log'] = digest(table.log)
            gs_colors = {c for p, c in enumerate(table.colors) if specs[p] == GS}
            captured['gs'] = digest([e['action'] for e in table.log if e['color'] in gs_colors])
        row, _ = arena.play_game(seed, 0, specs, 5000, capture_replay=capture)
        polls = [m for d in (row.get('plugin_diagnostics') or {}).values() for m in d.get('poll_ms', [])]
        upstream = [m for d in (row.get('plugin_diagnostics') or {}).values() for m in d.get('upstream_ms', [])]
        rows.append({'seed': seed, 'healthy': row['healthy'], 'winner_position': row['winner_position'],
                     'actions': row['actions'], 'turns': row['turns'], 'seconds': row['seconds'],
                     'log_sha256': captured.get('log'), 'gs_actions_sha256': captured.get('gs'),
                     'gs_decisions': len(polls), 'poll_ms': polls, 'upstream_ms': upstream})
    elapsed = time.perf_counter() - started
    polls = [m for r in rows for m in r['poll_ms']]
    upstream = [m for r in rows for m in r['upstream_ms']]
    decisions = len(polls)
    summary = {
        'games': len(rows), 'healthy': sum(r['healthy'] for r in rows), 'elapsed_s': round(elapsed, 2),
        'games_per_minute_one_process': round(60 * len(rows) / elapsed, 3),
        'seconds_per_game_median': statistics.median(r['seconds'] for r in rows),
        'gs_decisions': decisions,
        'gs_poll_ms': {'p50': pct(polls, .5), 'p95': pct(polls, .95), 'mean': statistics.fmean(polls)},
        'gs_upstream_ms': {'p50': pct(upstream, .5), 'p95': pct(upstream, .95), 'mean': statistics.fmean(upstream)},
        # wall time per GoodSettler decision including the arena's view, translation, IPC and submit
        'wall_ms_per_gs_decision': round(1000 * elapsed / decisions, 3) if decisions else None,
    }
    return {'first': first, 'specs': specs, 'summary': summary,
            'per_game': [{k: v for k, v in r.items() if k not in ('poll_ms', 'upstream_ms')} for r in rows]}


def compare(a: dict, b: dict) -> dict:
    """Full action parity between two samples. ``pass`` requires the same seat specs, the same unique seed set, every
    row healthy and both hashes present and equal on every seed. Anything less reports ``problems`` and fails; the
    seed-overlap counts are diagnostics only and never make a pass on their own."""
    problems = []
    if a.get('specs') != b.get('specs'):
        problems.append('seat specs differ')
    ra, rb = a.get('per_game') or [], b.get('per_game') or []
    sa, sb = [r.get('seed') for r in ra], [r.get('seed') for r in rb]
    for name, seeds in (('a', sa), ('b', sb)):
        if len(seeds) != len(set(seeds)):
            problems.append(f'duplicate seeds in {name}')
    if set(sa) != set(sb):
        problems.append(f'seed sets differ (only in a: {sorted(set(sa) - set(sb))}, only in b: {sorted(set(sb) - set(sa))})')
    if not sa:
        problems.append('no games')
    unhealthy = sorted({r.get('seed') for r in ra + rb if r.get('healthy') is not True})
    if unhealthy:
        problems.append(f'unhealthy rows at seeds {unhealthy}')
    missing = sorted({r.get('seed') for r in ra + rb if not r.get('log_sha256') or not r.get('gs_actions_sha256')})
    if missing:
        problems.append(f'missing hashes at seeds {missing}')
    ga, gb = {r.get('seed'): r for r in ra}, {r.get('seed'): r for r in rb}
    seeds = sorted(set(ga) & set(gb))
    key = ('log_sha256', 'gs_actions_sha256')
    differ = [s for s in seeds if tuple(ga[s].get(k) for k in key) != tuple(gb[s].get(k) for k in key)]
    if differ:
        problems.append(f'action logs differ at seeds {differ}')
    return {'seeds_compared': len(seeds), 'identical': len(seeds) - len(differ), 'differing_seeds': differ,
            'problems': problems, 'pass': not problems}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--first', type=int)
    ap.add_argument('--games', type=int, default=50)
    ap.add_argument('--fourth', help='seat spec for turn-order position 0 (default: a fourth GoodSettler seat)')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--profile', type=Path, help='directory for arena.pstats and worker.pstats')
    ap.add_argument('--compare', nargs=2, type=Path)
    args = ap.parse_args(argv)
    if args.compare:
        result = compare(*(json.loads(p.read_text()) for p in args.compare))
        print(json.dumps(result, indent=1))
        return 0 if result['pass'] else 1
    from tools.openhex.arena import source_revision
    if args.profile:
        args.profile.mkdir(parents=True, exist_ok=True)
        profile_worker(args.profile / 'worker.pstats')
        prof = cProfile.Profile()
        result = prof.runcall(run, args.first, args.games, args.fourth)
        from tools.openhex import goodsettler
        for worker in goodsettler.runtime.cache_info() and [goodsettler.runtime(os.getpid())]:
            worker.close()
        prof.dump_stats(args.profile / 'arena.pstats')
        pstats.Stats(str(args.profile / 'arena.pstats')).sort_stats('cumulative').print_stats(30)
    else:
        result = run(args.first, args.games, args.fourth)
    result['source'] = source_revision()
    print(json.dumps(result['summary'], indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
