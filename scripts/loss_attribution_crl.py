"""Loss attribution vs catanrl: at which kinds of decisions does production lose to catanrl-greedy?

    # pilot block of the declaration (allowed while the config is 'predeclared'), Cython as for every new run:
    uv run --group native --with numpy python scripts/cython_run.py -- uv run --group native --with numpy \\
        python scripts/loss_attribution_crl.py --config experiments/loss-attribution-crl.json --block pilot \\
        --out runs/loss-attribution-crl-pilot --workers 6
    # the full block (refused unless the config's status is 'ready'):
    ... scripts/loss_attribution_crl.py --config experiments/loss-attribution-crl.json --block full --out runs/X
    # re-aggregate a receipt, and size the full run from it:
    python scripts/loss_attribution_crl.py --analyze runs/loss-attribution-crl-pilot/receipt.json

Method and fidelity checks: ``tools/openhex/loss_attribution.py``. Per bucket the receipt reports decisions and
disagreements per game, the disagreement rate, forks played, the mean paired win delta B - A (catanrl's action
minus ours, both continued by our policy against the same catanrl opponents on the same RNG stream), the mean VP
delta, and the contribution to the gap per game (disagreements per game x mean delta), each with a 95% bootstrap
interval clustered by board (seed: its four seat rotations resample together). Descriptive: no gate. Exit 1 on
any fidelity failure (unhealthy trunk or branch, prefix mismatch, replay trace mismatch), 3 when ``--out``
exists.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path
from statistics import NormalDist, mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from tools.openhex.loss_attribution import BUCKETS  # noqa: E402

KIND = 'openhex-loss-attribution'
SCHEMA = 'loss-attribution-crl-v1'


def validate(config: dict) -> None:
    if config.get('kind') != KIND:
        raise ValueError(f'config kind must be {KIND!r}')
    for name, block in config['split'].items():
        if not (isinstance(block, list) and len(block) == 2 and all(isinstance(x, int) for x in block)):
            raise ValueError(f'block {name} must be [first, count]')
    s = config['sampling']
    if not (s['per_bucket'] >= 1 and s['max_forks'] >= 1):
        raise ValueError('sampling.per_bucket and sampling.max_forks must be >= 1')
    if len(config['opponents']) != 3:
        raise ValueError('three opponents required')


def tasks_for(config: dict, block: str) -> list[dict]:
    first, count = config['split'][block]
    s, f = config['sampling'], config['fidelity']
    out = []
    for i, seed in enumerate(range(first, first + count)):
        for rotation in range(4):
            k = i * 4 + rotation
            out.append({'seed': seed, 'rotation': rotation, 'candidate': config['candidate'],
                        'opponents': config['opponents'], 'max_actions': config['max_actions'],
                        'variant': config['shadow_variant'], 'per_bucket': s['per_bucket'],
                        'max_forks': s['max_forks'], 'replay_a': k % f['replay_a_every'] == 0,
                        'replay_plain': k % f['replay_plain_every'] == 0})
    return out


def _task(task):
    from tools.openhex.loss_attribution import run_trunk
    try:
        return run_trunk(task)
    except Exception as exc:  # noqa: BLE001 (a crash is a fidelity failure, recorded)
        return {'trunk': {'seed': task['seed'], 'rotation': task['rotation'], 'healthy': False,
                          'crash': f'{type(exc).__name__}: {exc}'[:500]}, 'forks': [], 'fidelity': {}}


def run_tasks(tasks, workers, log=None):
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'
    try:
        from scripts._worker_env import single_thread_blas
        ctx = multiprocessing.get_context('spawn')
        out = [None] * len(tasks)
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = {pool.submit(_task, t): i for i, t in enumerate(tasks)}
            for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                out[futures[fut]] = res = fut.result()
                if log:
                    t = res['trunk']
                    log(f'[{done}/{len(tasks)}] seed {t["seed"]} r{t["rotation"]} healthy={t.get("healthy")} '
                        f'won={t.get("won")} forks={len(res["forks"])} {res.get("seconds")}s')
        return out
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous


# ------------------------------------------------------------------------------------------------ analysis
def per_game(result: dict) -> dict:
    """Per-bucket counts and the fork-weighted sums of one trunk (weights: disagreements / forks in the bucket)."""
    out = {}
    tally = result.get('tally') or {}
    for b in BUCKETS:
        dec, dis, _ = tally.get(b, [0, 0, 0])
        forks = [f for f in result['forks'] if f['bucket'] == b]
        win = [f['b_won'] - f['a_won'] for f in forks]
        vp = [f['b_vp'] - f['a_vp'] for f in forks]
        out[b] = {'decisions': dec, 'disagreements': dis, 'forks': len(forks), 'win_sum': sum(win),
                  'vp_sum': sum(vp),
                  'contribution': dis * mean(win) if forks else 0.0,
                  'vp_contribution': dis * mean(vp) if forks else 0.0,
                  'weight_dis_with_forks': dis if forks else 0}
    return out


def estimate(games: list[dict]) -> dict:
    """Bucket estimates over trunk rows (each a ``per_game`` dict)."""
    n = len(games)
    out = {}
    for b in BUCKETS:
        rows = [g[b] for g in games]
        dec = sum(r['decisions'] for r in rows)
        dis = sum(r['disagreements'] for r in rows)
        w = sum(r['weight_dis_with_forks'] for r in rows)
        contrib = sum(r['contribution'] for r in rows)
        vpc = sum(r['vp_contribution'] for r in rows)
        out[b] = {'decisions_per_game': dec / n if n else None, 'disagreements_per_game': dis / n if n else None,
                  'disagreement_rate': dis / dec if dec else None, 'forks': sum(r['forks'] for r in rows),
                  'mean_win_delta': contrib / w if w else None, 'mean_vp_delta': vpc / w if w else None,
                  'contribution_per_game': contrib / n if n else None,
                  'vp_contribution_per_game': vpc / n if n else None}
    return out


def bootstrap(games_by_seed: dict, reps: int, seed: int) -> dict:
    rng = random.Random(seed)
    seeds = sorted(games_by_seed)
    draws = {b: {k: [] for k in ('disagreement_rate', 'mean_win_delta', 'contribution_per_game')} for b in BUCKETS}
    for _ in range(reps):
        sample = [g for s in (rng.choice(seeds) for _ in seeds) for g in games_by_seed[s]]
        est = estimate(sample)
        for b in BUCKETS:
            for k in draws[b]:
                if est[b][k] is not None:
                    draws[b][k].append(est[b][k])
    out = {}
    for b in BUCKETS:
        out[b] = {}
        for k, values in draws[b].items():
            values.sort()
            out[b][k] = ([round(values[int(.025 * (len(values) - 1))], 5), round(values[int(.975 * (len(values) - 1))], 5)]
                         if values else None)
    return out


def sizing(games_by_seed: dict, effect: float, alpha: float, power: float, per_fork_s: float,
           trunk_s: float, workers: int, forks_per_trunk: float) -> dict:
    """Boards needed so each bucket's contribution has a +-``effect`` resolution (paired normal, clustered sd)."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    out = {'effect': effect, 'alpha_two_sided': alpha, 'power': power, 'buckets': {}}
    worst = 0
    for b in BUCKETS:
        per_seed = [sum(g[b]['contribution'] for g in games) / len(games) for games in games_by_seed.values()]
        sigma = stdev(per_seed) if len(per_seed) > 1 else None
        boards = math.ceil((z * sigma / effect) ** 2) if sigma else 0
        out['buckets'][b] = {'planning_sigma_per_board': round(sigma, 5) if sigma is not None else None,
                             'boards': boards}
        worst = max(worst, boards)
    cost = 4 * worst * (trunk_s + forks_per_trunk * per_fork_s)
    out.update(boards=worst, games=4 * worst, cpu_hours=round(cost / 3600, 2),
               wall_hours_at_workers=round(cost / 3600 / workers, 2), workers=workers)
    return out


def delta_sizing(results: list[dict], effect: float, alpha: float, power: float, per_fork_s: float,
                 trunk_s: float, workers: int, forks_per_trunk: float) -> dict:
    """Trunks needed so each bucket's mean per-fork win delta has a +-``effect`` resolution.

    A bucket's contribution resolves to disagreements per game x ``effect``. The per-fork sigma is inflated by
    the board design effect (between-board variance of board-mean deltas over the within-bucket fork variance)."""
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    n_trunks = len(results)
    out = {'effect': effect, 'alpha_two_sided': alpha, 'power': power, 'buckets': {}}
    worst = 0
    for b in BUCKETS:
        forks = [(r['trunk']['seed'], f['b_won'] - f['a_won']) for r in results for f in r['forks'] if f['bucket'] == b]
        if len(forks) < 2:
            continue
        sigma = stdev([d for _, d in forks])
        boards = {}
        for seed, d in forks:
            boards.setdefault(seed, []).append(d)
        m = len(forks) / len(boards)
        board_means = [mean(v) for v in boards.values()]
        deff = max(1.0, (stdev(board_means) ** 2 * m) / sigma ** 2) if len(boards) > 1 and sigma else 1.0
        need = math.ceil((z * sigma / effect) ** 2 * deff) if sigma else 0
        trunks = math.ceil(need / (len(forks) / n_trunks))
        out['buckets'][b] = {'fork_sigma': round(sigma, 4), 'design_effect': round(deff, 3), 'forks': need,
                             'forks_per_trunk': round(len(forks) / n_trunks, 3), 'trunks': trunks}
        worst = max(worst, trunks)
    boards = math.ceil(worst / 4)
    cost = 4 * boards * (trunk_s + forks_per_trunk * per_fork_s)
    out.update(boards=boards, trunks=4 * boards, cpu_hours=round(cost / 3600, 2),
               wall_hours_at_workers=round(cost / 3600 / workers, 2), workers=workers)
    return out


def analyze(receipt: dict, effect=.01, alpha=.05, power=.8, workers=6, reps=2000) -> dict:
    results = receipt['results']
    healthy = [r for r in results if r['trunk'].get('healthy')]
    by_seed = {}
    for r in healthy:
        by_seed.setdefault(r['trunk']['seed'], []).append(per_game(r))
    games = [g for gs in by_seed.values() for g in gs]
    est = estimate(games)
    ci = bootstrap(by_seed, reps, 20261213)
    table = []
    for b in BUCKETS:
        row = {'bucket': b, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in est[b].items()}}
        row.update({f'{k}_ci95': ci[b][k] for k in ci[b]})
        table.append(row)
    table.sort(key=lambda r: -(r['contribution_per_game'] or 0))
    forks = [f for r in healthy for f in r['forks']]
    fork_s = [f['seconds'] for f in forks]
    trunk_s = [r['trunk']['seconds'] for r in healthy]
    shadow_ms = [rec['shadow_ms'] for r in healthy for rec in r['trunk']['records'] if rec.get('shadow_ms') is not None]
    fid = {'trunks': len(results), 'unhealthy_trunks': len(results) - len(healthy),
           'unhealthy_branches': sum(not f['b_healthy'] for f in forks),
           'prefix_mismatches': sum(not (f['override_applied'] or {}).get('prefix_ok') for f in forks),
           'replay_a': [0, 0], 'replay_plain': [0, 0],
           'shadow_errors': sum(bool(rec.get('error')) for r in healthy for rec in r['trunk']['records']),
           'shadow_none': sum('crl' in rec and rec['crl'] is None and 'unpaired' not in rec
                              for r in healthy for rec in r['trunk']['records']),
           'shadow_unpaired_steals': sum('unpaired' in rec for r in healthy for rec in r['trunk']['records']),
           'shadow_placeholder': sum('placeholder_winner' in rec for r in healthy for rec in r['trunk']['records']),
           'truncated_trunks': sum(r['trunk'].get('truncated', False) for r in healthy),
           'truncated_branches': sum(f['b_truncated'] for f in forks)}
    for r in healthy:
        for k in ('replay_a', 'replay_plain'):
            if k in r['fidelity']:
                fid[k][0] += r['fidelity'][k]['trace_equal'] and r['fidelity'][k]['healthy']
                fid[k][1] += 1
    fid['passed'] = (fid['unhealthy_trunks'] == 0 and fid['unhealthy_branches'] == 0 and fid['prefix_mismatches'] == 0
                     and all(a == b for a, b in (fid['replay_a'], fid['replay_plain'])))
    wins = sum(r['trunk']['won'] for r in healthy)
    out = {'trunk_games': len(healthy), 'boards': len(by_seed), 'trunk_wins': wins,
           'trunk_win_share': round(wins / len(healthy), 4) if healthy else None,
           'decisions_per_game': round(mean(r['trunk']['decisions_ours'] for r in healthy), 2) if healthy else None,
           'forks': len(forks), 'table': table, 'fidelity': fid,
           'cost': {'per_fork_s_mean': round(mean(fork_s), 3) if fork_s else None,
                    'trunk_s_mean': round(mean(trunk_s), 3) if trunk_s else None,
                    'shadow_ms_p50': sorted(shadow_ms)[len(shadow_ms) // 2] if shadow_ms else None,
                    'shadow_ms_mean': round(mean(shadow_ms), 2) if shadow_ms else None}}
    if len(by_seed) > 1 and fork_s:
        out['sizing'] = sizing(by_seed, effect, alpha, power, mean(fork_s), mean(trunk_s), workers,
                               len(forks) / len(healthy))
        out['delta_sizing'] = {str(e): delta_sizing(healthy, e, alpha, power, mean(fork_s), mean(trunk_s), workers,
                                                    len(forks) / len(healthy)) for e in (.01, .02, .03)}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--block', choices=('pilot', 'full'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--limit', type=int, help='first N trunks only (a smoke, never a receipt for the record)')
    parser.add_argument('--analyze', type=Path, help='re-aggregate a receipt')
    args = parser.parse_args(argv)
    if args.analyze:
        print(json.dumps(analyze(json.loads(args.analyze.read_text())), indent=2))
        return 0
    raw = args.config.read_bytes()
    config = json.loads(raw)
    validate(config)
    if args.block == 'full' and config.get('status') != 'ready':
        print(f'refused: full block needs status ready (is {config.get("status")!r})', file=sys.stderr)
        return 2
    receipt_path = args.out / 'receipt.json'
    if receipt_path.exists():
        print(f'refused: {receipt_path} exists', file=sys.stderr)
        return 3
    from scripts.openhex_build import verify
    from tools.openhex import catanrl
    from tools.openhex.arena import source_revision
    pinned = verify()
    crl_identity = catanrl.probe(config['shadow_variant'])
    tasks = tasks_for(config, args.block)[:args.limit] if args.limit else tasks_for(config, args.block)
    started = time.time()
    results = run_tasks(tasks, args.workers, log=lambda m: print(m, file=sys.stderr, flush=True))
    elapsed = time.time() - started
    if catanrl.probe(config['shadow_variant']) != crl_identity:
        raise RuntimeError('catanrl identity changed during the run')
    try:
        from catan_ai.engine import BACKEND as backend
    except Exception:  # noqa: BLE001
        backend = None
    receipt = {'kind': KIND, 'schema': SCHEMA, 'config': config,
               'config_sha256': hashlib.sha256(raw).hexdigest(), 'block': args.block,
               'seeds': config['split'][args.block], 'limit': args.limit, 'source': source_revision(),
               'openhex': pinned, 'catanrl': crl_identity, 'engine_backend': backend, 'python_hash_seed': '0',
               'workers': args.workers, 'elapsed_s': round(elapsed, 2), 'results': results}
    args.out.mkdir(parents=True, exist_ok=True)
    raw_path = args.out / 'results.json'   # the games first: an analysis failure never loses them
    raw_path.write_text(json.dumps(receipt, indent=1, default=str) + '\n')
    receipt['analysis'] = analyze(receipt, workers=args.workers)
    tmp = receipt_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, indent=1, default=str) + '\n')
    os.link(tmp, receipt_path)
    tmp.unlink()
    raw_path.unlink()
    print(json.dumps(receipt['analysis'], indent=2))
    return 0 if receipt['analysis']['fidelity']['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
