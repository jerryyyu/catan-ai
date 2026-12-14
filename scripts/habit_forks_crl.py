"""Habit forks vs catanrl: does each flagged Release 14 habit cost wins when the other three seats are catanrl?

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 python scripts/habit_forks_crl.py \\
        --config experiments/habit-forks-crl-v1.json --block main --out runs/habit-forks-crl-v1 --workers 6
    # smoke (plumbing only, never a receipt for the record): --block smoke --boards 2 --k 1
    python scripts/habit_forks_crl.py --analyze runs/habit-forks-crl-v1/receipt.json

Method, triggers and fidelity checks: ``tools/openhex/habit_forks.py``. Stage 1 plays trunks (Release 14 vs 3x
catanrl, every board in all four seat rotations) in batches of boards until every frequent habit has at least
``sizing.target`` instances or ``sizing.max_boards`` boards are played; the stop looks at instance counts only,
never at an outcome. Stage 2 forks each instance (``sizing.cap`` per habit at most, a seeded draw when more),
``k`` playouts per arm with common random numbers. Descriptive: per habit the mean arm difference (alt - habit
win rate) with a board-clustered 95% bootstrap interval, the habit's frequency per game and the value net's
agreement with the playout winner. Exit 1 on any fidelity failure, 3 when ``--out`` exists.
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
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

KIND = 'openhex-habit-forks'
SCHEMA = 'habit-forks-crl-v1'
HABITS = ('H1', 'H2', 'H3', 'H4', 'H5')


def validate(config: dict) -> None:
    if config.get('kind') != KIND:
        raise ValueError(f'config kind must be {KIND!r}')
    s = config['sizing']
    if not (s['target'] >= 1 and s['cap'] >= s['target'] and s['max_boards'] >= s['batch_boards'] >= 1):
        raise ValueError('sizing needs 1 <= target <= cap and 1 <= batch_boards <= max_boards')
    if set(s['frequent']) - set(HABITS) or config['forks']['k'] < 1:
        raise ValueError('frequent habits must be among H1-H5 and k >= 1')
    first, count = config['split']['main']
    if count < s['max_boards']:
        raise ValueError('the main block must hold max_boards boards')


# ------------------------------------------------------------------------------------------------ workers
def _task(task):
    from tools.openhex import habit_forks as hf
    try:
        return hf.run_trunk(task) if task['kind'] == 'trunk' else hf.run_instance(task)
    except Exception as exc:  # noqa: BLE001 (a crash is a fidelity failure, recorded)
        return {'task': {k: v for k, v in task.items() if k != 'instance'}, 'crash': f'{type(exc).__name__}: {exc}'[:500]}


class Pool:
    def __init__(self, workers):
        from scripts._worker_env import single_thread_blas
        os.environ['PYTHONHASHSEED'] = '0'
        self._blas = single_thread_blas(workers)
        self._blas.__enter__()
        self.pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers,
                                                           mp_context=multiprocessing.get_context('spawn'))

    def map(self, tasks, log, label):
        out = [None] * len(tasks)
        futures = {self.pool.submit(_task, t): i for i, t in enumerate(tasks)}
        for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            out[futures[fut]] = res = fut.result()
            if done % 16 == 0 or done == len(tasks):
                log(f'{label} [{done}/{len(tasks)}] last {res.get("seconds")}s crash={res.get("crash")}')
        return out

    def close(self):
        self.pool.shutdown()
        self._blas.__exit__(None, None, None)


def trunk_tasks(config, seeds, offset):
    every = config['fidelity']['replay_plain_every']
    out = []
    for i, seed in enumerate(seeds, offset):
        for rotation in range(4):
            out.append({'kind': 'trunk', 'seed': seed, 'rotation': rotation, 'max_actions': config['max_actions'],
                        'variant': config['shadow_variant'],
                        'replay_plain': (i * 4 + rotation) % every == 0})
    return out


def counts(trunks) -> dict:
    out = dict.fromkeys(HABITS, 0)
    for t in trunks:
        for inst in t.get('instances') or []:
            out[inst['habit']] += 1
    return out


def select(trunks, habit, cap) -> list[tuple[dict, dict]]:
    pool = [(t['trunk'], inst) for t in trunks if t.get('trunk', {}).get('healthy')
            for inst in t['instances'] if inst['habit'] == habit]
    if len(pool) > cap:
        rng = random.Random(f'habit-forks-select:{habit}')
        pool = sorted(rng.sample(pool, cap), key=lambda p: (p[0]['seed'], p[0]['rotation'], p[1]['index']))
    return pool


# ------------------------------------------------------------------------------------------------ analysis
def instance_delta(fork: dict) -> dict:
    pairs = [p for p in fork.get('playouts') or [] if p['alt']['healthy'] and p['habit']['healthy']
             and not p['alt']['truncated'] and not p['habit']['truncated']]
    if not pairs:
        return {'pairs': 0, 'd': None}
    alt = fmean(p['alt']['won'] for p in pairs)
    hab = fmean(p['habit']['won'] for p in pairs)
    return {'pairs': len(pairs), 'alt': alt, 'habit': hab, 'd': alt - hab}


def cluster_ci(rows, reps=2000, seed=20261214):
    """Mean of row ``d`` with a board-clustered bootstrap 95% interval and the clustered normal SE."""
    by_board = {}
    for r in rows:
        by_board.setdefault(r['seed'], []).append(r['d'])
    if not rows:
        return {'n': 0, 'boards': 0, 'mean': None, 'ci95': None, 'se_clustered': None}
    boards = sorted(by_board)
    total = sum(len(v) for v in by_board.values())
    mean = sum(sum(v) for v in by_board.values()) / total
    rng = random.Random(seed)
    draws = []
    for _ in range(reps):
        sample = [by_board[rng.choice(boards)] for _ in boards]
        n = sum(len(v) for v in sample)
        draws.append(sum(sum(v) for v in sample) / n)
    draws.sort()
    G = len(boards)
    resid = [sum(x - mean for x in by_board[b]) for b in boards]
    se = math.sqrt(G / max(G - 1, 1) * sum(e * e for e in resid)) / total if G > 1 else None
    return {'n': total, 'boards': G, 'mean': round(mean, 5),
            'ci95': [round(draws[int(.025 * (reps - 1))], 5), round(draws[int(.975 * (reps - 1))], 5)],
            'se_clustered': round(se, 5) if se is not None else None}


def agreement(rows):
    informative = [r for r in rows if r['d'] != 0 and r.get('m') is not None and r['m'] != 0]
    out = {'informative': len(informative),
           'sign_agreement': round(sum((r['m'] > 0) == (r['d'] > 0) for r in informative) / len(informative), 4)
           if informative else None,
           'net_prefers_alt': sum(r.get('m') is not None and r['m'] > 0 for r in rows)}
    usable = [r for r in rows if r.get('m') is not None and abs(r['m']) < 1e8]
    if len(usable) > 2 and len({r['d'] for r in usable}) > 1 and len({r['m'] for r in usable}) > 1:
        from statistics import correlation
        out['corr_margin_d'] = round(correlation([r['m'] for r in usable], [r['d'] for r in usable]), 4)
    return out


def analyze(receipt: dict) -> dict:
    trunks = receipt['trunks']
    forks = receipt['forks']
    healthy = [t for t in trunks if t.get('trunk', {}).get('healthy')]
    n_games = len(healthy)
    hits = dict.fromkeys(HABITS, 0)
    for t in healthy:
        for c in t['trunk'].get('candidates') or []:
            hits[c['habit']] += 1
    inst = counts(healthy)
    index = {(t['trunk']['seed'], t['trunk']['rotation'], i['index'], i['habit']): i
             for t in healthy for i in t['instances']}
    rows = {h: [] for h in HABITS}
    for f in forks:
        if 'crash' in f:
            continue
        meta = index[(f['seed'], f['rotation'], f['index'], f['habit'])]
        d = instance_delta(f)
        if d['d'] is None:
            continue
        m = None if meta['v_alt'] is None or meta['v_habit'] is None else meta['v_alt'] - meta['v_habit']
        rows[f['habit']].append({'seed': f['seed'], 'd': d['d'], 'm': m, 'r14': meta['r14']['type'],
                                 'pairs': d['pairs']})
    table = {}
    for h in HABITS:
        r = rows[h]
        entry = {'trigger_hits_per_game': round(hits[h] / n_games, 4) if n_games else None,
                 'instances_per_game': round(inst[h] / n_games, 4) if n_games else None,
                 'instances': inst[h], 'forked': len(r),
                 'alt_minus_habit': cluster_ci(r), 'value_net': agreement(r)}
        ci = entry['alt_minus_habit']['ci95']
        entry['real_cost'] = bool(ci and ci[0] > 0)
        if h == 'H1':
            bought = [x for x in r if x['r14'] == 'buy_development']
            entry['slice_r14_bought'] = {'alt_minus_habit': cluster_ci(bought), 'value_net': agreement(bought)}
            other = [x for x in r if x['r14'] != 'buy_development']
            entry['slice_r14_other'] = {'alt_minus_habit': cluster_ci(other)}
        table[h] = entry
    playouts = [p[a] for f in forks if 'crash' not in f for p in f['playouts'] for a in ('alt', 'habit')]
    det = [f['determinism'] for f in forks if 'determinism' in f]
    replays = [t['replay_plain'] for t in healthy if 'replay_plain' in t]
    fid = {'trunks': len(trunks), 'unhealthy_trunks': len(trunks) - n_games,
           'truncated_trunks': sum(t['trunk'].get('truncated', False) for t in healthy),
           'fork_tasks_crashed': sum('crash' in f for f in forks),
           'playouts': len(playouts), 'unhealthy_playouts': sum(not p['healthy'] for p in playouts),
           'truncated_playouts': sum(p['truncated'] for p in playouts),
           'prefix_mismatches': sum(not (p.get('fork_check') or {}).get('prefix_ok') for p in playouts),
           'forced_failures': sum(not (p.get('fork_check') or {}).get('forced_ok', False) for p in playouts),
           'natural_mismatches': sum((p.get('fork_check') or {}).get('natural_ok') is False for p in playouts),
           'determinism': [sum(d['trace_equal'] and d['healthy'] for d in det), len(det)],
           'replay_plain': [sum(r['trace_equal'] and r['healthy'] for r in replays), len(replays)],
           'shadow_asks': sum(t['trunk'].get('shadow_asks', 0) for t in healthy)}
    fid['passed'] = (fid['unhealthy_trunks'] == 0 and fid['fork_tasks_crashed'] == 0
                     and fid['unhealthy_playouts'] == 0 and fid['prefix_mismatches'] == 0
                     and fid['forced_failures'] == 0 and fid['natural_mismatches'] == 0
                     and fid['determinism'][0] == fid['determinism'][1]
                     and fid['replay_plain'][0] == fid['replay_plain'][1])
    wins = sum(t['trunk']['won'] for t in healthy)
    return {'games': n_games, 'boards': len({t['trunk']['seed'] for t in healthy}), 'r14_trunk_wins': wins,
            'r14_trunk_win_rate': round(wins / n_games, 4) if n_games else None,
            'habits': table, 'fidelity': fid,
            'cost': {'trunk_s_mean': round(fmean(t['seconds'] for t in healthy), 2) if healthy else None,
                     'instance_s_mean': round(fmean(f['seconds'] for f in forks if 'seconds' in f), 2)
                     if forks else None},
            'note': 'alt_minus_habit: win rate of the alternative minus the habit, both continued by Release 14 vs '
                    'catanrl; > 0 means the habit costs wins. real_cost: the 95% interval lies above 0.'}


# ------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--block', choices=('smoke', 'main'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--boards', type=int, help='smoke only: number of boards')
    parser.add_argument('--k', type=int, help='smoke only: playouts per arm')
    parser.add_argument('--trunks-only', action='store_true', help='smoke only: stop after stage 1')
    parser.add_argument('--analyze', type=Path)
    args = parser.parse_args(argv)
    if args.analyze:
        print(json.dumps(analyze(json.loads(args.analyze.read_text())), indent=1))
        return 0
    raw = args.config.read_bytes()
    config = json.loads(raw)
    validate(config)
    if args.block == 'main' and (config.get('status') != 'ready' or args.boards or args.k or args.trunks_only):
        print('refused: the main block needs status ready and no smoke overrides', file=sys.stderr)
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
    sizing, k = config['sizing'], args.k or config['forks']['k']
    first, count = config['split'][args.block]
    max_boards = min(args.boards or sizing['max_boards'], count)

    def log(msg):
        print(f'{time.strftime("%H:%M:%S")} {msg}', file=sys.stderr, flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    pool = Pool(args.workers)
    trunks, boards = [], 0
    try:
        while boards < max_boards:
            batch = list(range(first + boards, first + min(boards + sizing['batch_boards'], max_boards)))
            trunks += pool.map(trunk_tasks(config, batch, boards), log, f'trunks {batch[0]}+{len(batch)}')
            boards += len(batch)
            have = counts(trunks)
            log(f'boards {boards}: instances {have}')
            if all(have[h] >= sizing['target'] for h in sizing['frequent']):
                break
        stage1 = time.time() - started
        receipt = {'kind': KIND, 'schema': SCHEMA, 'config': config, 'config_sha256': hashlib.sha256(raw).hexdigest(),
                   'block': args.block, 'boards_played': boards, 'smoke_overrides': {'boards': args.boards, 'k': args.k},
                   'source': source_revision(), 'openhex': pinned, 'catanrl': crl_identity,
                   'python_hash_seed': '0', 'workers': args.workers, 'stage1_s': round(stage1, 1), 'trunks': trunks,
                   'forks': []}
        (args.out / 'trunks.json').write_text(json.dumps(receipt, default=str) + '\n')
        if args.trunks_only:
            print(json.dumps({'boards': boards, 'trunks': len(trunks), 'instances': counts(trunks),
                              'trunk_s': fmean(t['seconds'] for t in trunks if 'seconds' in t)}))
            return 0
        tasks, every = [], config['fidelity']['determinism_every']
        for h in HABITS:
            for trunk, inst in select(trunks, h, sizing['cap']):
                tasks.append({'kind': 'instance', 'seed': trunk['seed'], 'rotation': trunk['rotation'],
                              'max_actions': config['max_actions'], 'instance': inst, 'k': k,
                              'determinism': len(tasks) % every == 0})
        log(f'stage 2: {len(tasks)} instances x {k} playouts per arm')
        receipt['forks'] = pool.map(tasks, log, 'forks')
    finally:
        pool.close()
    if catanrl.probe(config['shadow_variant']) != crl_identity:
        raise RuntimeError('catanrl identity changed during the run')
    from catan_ai.engine import BACKEND
    receipt.update(engine_backend=BACKEND, elapsed_s=round(time.time() - started, 1))
    raw_path = args.out / 'results.json'
    raw_path.write_text(json.dumps(receipt, default=str) + '\n')
    receipt['analysis'] = analyze(receipt)
    tmp = receipt_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, indent=1, default=str) + '\n')
    os.link(tmp, receipt_path)
    tmp.unlink()
    raw_path.unlink()
    (args.out / 'trunks.json').unlink()
    print(json.dumps(receipt['analysis'], indent=1))
    return 0 if receipt['analysis']['fidelity']['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
