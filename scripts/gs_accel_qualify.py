"""Qualify the C++/Accelerate GoodSettler backend (#481) against the pinned PyTorch GoodSettler seat.

Declaration: experiments/gs-accel-qualification.json. Two parts, both predeclared, both must pass:

(a) parity: the same GS x 4 games (every seat GoodSettler, rotation 0) played once with four PyTorch seats and once
    with four accel seats; full OpenHex action logs compared game by game (divergence rate, first-divergence
    analysis), plus an accel replay of the first seeds in fresh processes (determinism).
(b) equivalence: Release 18 + 3x accel vs Release 18 + 3x PyTorch on the same seeds and rotations, played by the
    arena (experiments/gs-accel-equivalence.json); this script reads both receipts and applies the predeclared TOST.

    gs_accel_qualify.py parity CONFIG --out DIR [--workers N] [--smoke] [--admit-only]
    gs_accel_qualify.py verdict CONFIG RUN_DIR [--out FILE]      # RUN_DIR/parity/parity.json + RUN_DIR/equivalence/

Exit codes: 0 PASS (or a finished parity run / admit-only), 1 FAIL, 2 refused (identity, declaration, inventory).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing
import concurrent.futures
import os
from pathlib import Path
from statistics import NormalDist, mean, stdev
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts import openhex_arena as cli  # noqa: E402
from tools.openhex.arena import AdmissionRefused, PairingRefused, wilson  # noqa: E402

KIND = 'gs-accel-qualification'
STOCK = cli.GOODSETTLER_SEAT + ':uniform'
ACCEL = cli.GOODSETTLER_ACCEL_SEAT + ':uniform'
ROW_KEYS = ('seed', 'rotation', 'seats', 'winner_position', 'vp', 'turns', 'actions', 'truncated', 'rejected',
            'bridge_errors', 'crash', 'healthy', 'seconds')


class Refused(Exception):
    pass


def load(path: Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    if config.get('kind') != KIND:
        raise Refused(f'{path}: kind must be {KIND!r}')
    if config['backends'] != {'stock': STOCK, 'accel': ACCEL}:
        raise Refused(f'{path}: backends must be {{stock: {STOCK}, accel: {ACCEL}}}')
    return config, hashlib.sha256(raw).hexdigest()


def trace_sha256(log: list) -> str:
    """The arena's ``action_trace_sha256`` of a table log."""
    return hashlib.sha256(json.dumps(log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


# ------------------------------------------------------------------------------------------- (a) parity games
def seal(config: dict) -> dict:
    """Both backends' identities from this process, refused unless pinned (same probes as arena admission)."""
    runtime = config['runtime']
    try:
        return {'stock': cli.probe_goodsettler(runtime['torch'], STOCK),
                'accel': cli.probe_goodsettler_accel(runtime, ACCEL)}
    except AdmissionRefused as exc:
        raise Refused(str(exc)) from exc


def _play(task):
    """One GS x 4 game at rotation 0; the full table log is written to ``log_path`` (gzip JSON)."""
    seed, spec, max_actions, log_path = task
    from tools.openhex.arena import play_game
    logs = []
    row, _ = play_game(seed, 0, [spec] * 4, max_actions, capture_replay=lambda table: logs.append(list(table.log)))
    out = {k: row.get(k) for k in ROW_KEYS}
    out['runtimes'] = [(row.get('plugin_diagnostics') or {}).get(str(p), {}).get('runtime') for p in range(4)]
    if logs:   # arena captures only healthy games with a winner; any other game has no log (counted divergent)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(log_path, 'wt') as fh:
            json.dump(logs[0], fh, separators=(',', ':'))
        out['log_sha256'], out['log_len'] = trace_sha256(logs[0]), len(logs[0])
    else:
        out['log_sha256'], out['log_len'] = None, None
    return out


def play(seeds: list[int], spec: str, max_actions: int, logs: Path, workers: int) -> tuple[list[dict], float]:
    """Play ``seeds`` with four ``spec`` seats in ``workers`` fresh spawned processes; (rows, elapsed seconds)."""
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'
    tasks = [(s, spec, max_actions, str(logs / f'{s}.json.gz')) for s in seeds]
    started = time.time()
    try:
        from scripts._worker_env import single_thread_blas
        context = multiprocessing.get_context('spawn')
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            rows = list(pool.map(_play, tasks, chunksize=1))
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous
    return rows, time.time() - started


def check_runtimes(rows: list[dict], sealed: dict, label: str) -> None:
    for row in rows:
        for position, runtime in enumerate(row['runtimes']):
            if runtime != sealed:
                raise Refused(f'{label} seed {row["seed"]} position {position}: runtime differs from the seal')


def _read_log(path: Path) -> list | None:
    if not path.exists():
        return None
    with gzip.open(path, 'rt') as fh:
        return json.load(fh)


def first_divergence(stock: list | None, accel: list | None) -> dict:
    """Where two table logs of one game first differ (None logs: unverifiable, counted divergent)."""
    if stock is None or accel is None:
        return {'index': None, 'reason': 'log not captured (unhealthy or no winner)'}
    i = next((k for k, (a, b) in enumerate(zip(stock, accel)) if a != b), min(len(stock), len(accel)))
    a = stock[i] if i < len(stock) else None
    b = accel[i] if i < len(accel) else None
    kind = lambda e: ((e or {}).get('action') or {}).get('type')   # noqa: E731
    return {'index': i, 'stock_len': len(stock), 'accel_len': len(accel),
            'fraction': round(i / max(len(stock), 1), 4), 'colors': [(a or {}).get('color'), (b or {}).get('color')],
            'stock': a, 'accel': b, 'same_action_type': kind(a) == kind(b), 'preceding': stock[max(0, i - 3):i]}


def parity_bar(rows: list[dict], replay: dict, bar: dict) -> dict:
    n = len(rows)
    divergent = [r for r in rows if not r['identical']]
    unhealthy = sum(not r['stock']['healthy'] for r in rows) + sum(not r['accel']['healthy'] for r in rows)
    checks = {'unhealthy': unhealthy <= bar['max_unhealthy'],
              'determinism': not replay['differing'],
              'divergent': len(divergent) <= bar['max_divergent']}
    return {'games_paired': n, 'divergent': len(divergent), 'divergence_rate': round(len(divergent) / n, 5),
            'divergence_wilson95': wilson(len(divergent), n), 'unhealthy': unhealthy,
            'truncated': {b: sum(bool(r[b]['truncated']) for r in rows) for b in ('stock', 'accel')},
            'same_winner': sum(r['stock']['winner_position'] == r['accel']['winner_position'] for r in rows),
            'same_winner_among_divergent': sum(r['stock']['winner_position'] == r['accel']['winner_position']
                                               for r in divergent),
            'first_divergence_same_type': sum(bool((r['first_divergence'] or {}).get('same_action_type'))
                                              for r in divergent),
            'checks': checks, 'verdict': 'PASS' if all(checks.values()) else 'FAIL'}


def run_parity(config_path: Path, out: Path, workers: int, smoke: bool, admit_only: bool) -> int:
    from scripts.artifact_guard import refuse_existing
    from scripts.openhex_build import verify
    from tools.openhex.arena import source_revision
    config, sha = load(config_path)
    if config.get('status') != 'ready':
        raise Refused(f'{config_path} has status {config.get("status")!r}')
    block = config['smoke'] if smoke else config['parity']
    first, count = block['seeds']
    seeds = list(range(first, first + count))
    replay_seeds = seeds[:block['determinism_replay']]
    refuse_existing(out / 'parity.json')
    sealed = seal(config)
    print(json.dumps({'admitted': {k: v.get('accel_binary_sha256', v.get('torch')) for k, v in sealed.items()},
                      'seeds': [first, count], 'smoke': smoke}), file=sys.stderr)
    if admit_only:
        return 0
    max_actions = int(config['max_actions'])
    accel, t_accel = play(seeds, ACCEL, max_actions, out / 'logs/accel', workers)
    check_runtimes(accel, sealed['accel'], 'accel')
    again, t_again = play(replay_seeds, ACCEL, max_actions, out / 'logs/accel-replay', workers)
    check_runtimes(again, sealed['accel'], 'accel replay')
    stock, t_stock = play(seeds, STOCK, max_actions, out / 'logs/stock', workers)
    check_runtimes(stock, sealed['stock'], 'stock')
    by_seed = {r['seed']: r for r in accel}
    replay = {'seeds': len(again), 'rows': [{'seed': r['seed'], 'log_sha256': r['log_sha256']} for r in again],
              'differing': [r['seed'] for r in again
                            if r['log_sha256'] is None or r['log_sha256'] != by_seed[r['seed']]['log_sha256']]}
    rows = []
    for s, a in zip(stock, accel, strict=True):
        same = s['log_sha256'] is not None and s['log_sha256'] == a['log_sha256']
        fd = None if same else first_divergence(_read_log(out / f'logs/stock/{s["seed"]}.json.gz'),
                                                _read_log(out / f'logs/accel/{a["seed"]}.json.gz'))
        rows.append({'seed': s['seed'], 'identical': same, 'first_divergence': fd,
                     'stock': {k: v for k, v in s.items() if k != 'runtimes'},
                     'accel': {k: v for k, v in a.items() if k != 'runtimes'}})
    result = parity_bar(rows, replay, config['parity']['bar'])
    receipt = {
        'kind': 'gs-accel-parity', 'smoke': smoke, 'config': config, 'config_path': str(config_path),
        'config_sha256': sha, 'source': source_revision(), 'openhex': verify(), 'identities': sealed,
        'seeds': [first, count], 'rotation': 0, 'workers': workers, 'max_actions': max_actions,
        'elapsed_s': {'stock': round(t_stock, 2), 'accel': round(t_accel, 2), 'accel_replay': round(t_again, 2)},
        'games_per_minute': {'stock': round(60 * count / t_stock, 2), 'accel': round(60 * count / t_accel, 2)},
        'speedup': round(t_stock / t_accel, 3) if t_accel else None,
        'determinism_replay': replay, 'result': result, 'per_game': rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / 'parity.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps({k: receipt[k] for k in ('elapsed_s', 'speedup', 'determinism_replay')} | result), file=sys.stderr)
    return 0


# ------------------------------------------------------------------------------------------- (b) equivalence
def equivalence(config: dict, receipts: dict[str, dict]) -> dict:
    """TOST on the paired per-seed win share of the declared seat, accel table minus PyTorch table."""
    from tools.openhex.arena import (MAX_UNHEALTHY_FRACTION, MIN_LCB_SEEDS, _same_identity, check_declared,
                                     row_healthy, seed_shares, verify_inventory)
    eq = config['equivalence']
    raw = (ROOT / eq['config']).read_bytes()
    declared, declared_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
    names = {'accel': eq['accel_matchup'], 'stock': eq['stock_matchup']}
    rows = {}
    for side, name in names.items():
        r = receipts[side]
        if r.get('config_sha256') != declared_sha:
            raise Refused(f'{name}: receipt config sha256 is not the declared {eq["config"]}')
        if list(r.get('shard', [0, 1])) != [0, 1]:
            raise Refused(f'{name}: a shard; merge first')
        try:
            check_declared(r, name, declared, name)
            cli.check_goodsettler_rows(r)
            rows[side] = verify_inventory(r, name)
        except PairingRefused as exc:
            raise Refused(str(exc)) from exc
        unhealthy = sum(not row_healthy(row) for row in rows[side])
        if unhealthy > MAX_UNHEALTHY_FRACTION * len(rows[side]):
            raise Refused(f'{name}: {unhealthy} unhealthy games')
        want = [eq['seat'], *([ACCEL if side == 'accel' else STOCK] * 3)]
        if [r['matchup']['candidate'], *r['matchup']['opponents']] != want:
            raise Refused(f'{name}: lineup is not {want}')
    if receipts['accel'].get('admission') != receipts['stock'].get('admission'):
        raise Refused('the two matchups sealed different admissions')
    try:
        _same_identity([('accel', receipts['accel']), ('stock', receipts['stock'])])
    except PairingRefused as exc:
        raise Refused(str(exc)) from exc
    a, b = seed_shares(rows['accel']), seed_shares(rows['stock'])
    if sorted(a) != sorted(b):
        raise Refused('seed sets differ')
    diffs = [a[s] - b[s] for s in sorted(a)]
    n, margin, alpha, floor = len(diffs), eq['margin'], eq['alpha'], eq['variance_floor']
    point, sd = mean(diffs), (stdev(diffs) if n > 1 else 0.0)
    se = max(floor, sd) / math.sqrt(n)
    z = NormalDist().inv_cdf(1 - alpha)
    lower, upper = point - z * se, point + z * se
    clean = not any(receipts[s]['source'].get('dirty', True) for s in names)
    checks = {'lower_above_-margin': lower > -margin, 'upper_below_margin': upper < margin,
              'seeds': n >= MIN_LCB_SEEDS, 'clean_source': clean}
    keyed = {s: {(row['seed'], row['rotation']): row for row in rows[s]} for s in names}
    same = sum(all(keyed['accel'][k].get(f) == row.get(f) for f in ('winner_position', 'vp', 'turns', 'actions'))
               for k, row in keyed['stock'].items())
    wins = {s: sum(bool(row.get('candidate_won')) for row in rows[s]) for s in names}
    return {'seeds': n, 'margin': margin, 'alpha': alpha, 'variance_floor': floor, 'point': round(point, 5),
            'sd': round(sd, 5), 'se_floored': round(se, 5), 'tost_ci': [round(lower, 5), round(upper, 5)],
            'win_share': {s: round(wins[s] / len(rows[s]), 5) for s in names},
            'wilson95': {s: wilson(wins[s], len(rows[s])) for s in names},
            'games_with_identical_outcome': same, 'games': len(keyed['stock']),
            'games_per_minute': {s: receipts[s].get('games_per_minute') for s in names},
            'checks': checks, 'verdict': 'PASS' if all(checks.values()) else 'FAIL'}


def _log_hash(path: Path) -> str | None:
    log = _read_log(path)
    return None if log is None else trace_sha256(log)


def recheck_parity(config: dict, parity: dict, logs: Path) -> tuple[list[dict], dict, dict]:
    """(rows, replay, result) of a parity receipt rebuilt from its retained evidence, never from its own flags.

    Codex HOLD on #520 @8485a64: the rows must be exactly the declared seeds once each, rotation 0 on both sides;
    every captured log hash must match its retained gzip log under ``logs``; health is recomputed from the raw
    fields; equality comes from the log hashes (the ``identical`` flag is ignored); the replay must be exactly the
    declared first seeds with retained logs, compared against the first accel run here."""
    from tools.openhex.arena import row_healthy
    block = config['parity']
    first, count = block['seeds']
    declared = list(range(first, first + count))
    rows_in = parity.get('per_game') or []
    if [r.get('seed') for r in rows_in] != declared:
        raise Refused(f'parity rows are not exactly the declared seeds {first}+{count} once each, in order')
    rows = []
    for r in rows_in:
        sides = {}
        for side in ('stock', 'accel'):
            g = dict(r[side])
            if g.get('seed') != r['seed'] or g.get('rotation') != 0:
                raise Refused(f'parity seed {r["seed"]} {side}: not seed {r["seed"]} at rotation 0')
            path = logs / side / f'{r["seed"]}.json.gz'
            if g.get('log_sha256') is not None and _log_hash(path) != g['log_sha256']:
                raise Refused(f'parity seed {r["seed"]} {side}: log hash does not match its retained log')
            g['healthy'] = row_healthy(g)
            sides[side] = g
        same = sides['stock']['log_sha256'] is not None and sides['stock']['log_sha256'] == sides['accel']['log_sha256']
        rows.append({'seed': r['seed'], 'identical': same, 'first_divergence': r.get('first_divergence'), **sides})
    want = declared[:block['determinism_replay']]
    replay_rows = (parity.get('determinism_replay') or {}).get('rows') or []
    if [x.get('seed') for x in replay_rows] != want:
        raise Refused(f'the determinism replay is not exactly the declared first {len(want)} seeds')
    accel = {r['seed']: r['accel']['log_sha256'] for r in rows}
    differing = []
    for x in replay_rows:
        got = x.get('log_sha256')
        if got is not None and _log_hash(logs / 'accel-replay' / f'{x["seed"]}.json.gz') != got:
            raise Refused(f'replay seed {x["seed"]}: log hash does not match its retained log')
        if got is None or got != accel[x['seed']]:
            differing.append(x['seed'])
    replay = {'seeds': len(replay_rows), 'differing': differing}
    return rows, replay, parity_bar(rows, replay, block['bar'])


def verdict(config_path: Path, run_dir: Path) -> dict:
    config, sha = load(config_path)
    parity = json.loads((run_dir / 'parity/parity.json').read_text())
    if parity.get('smoke') or parity.get('config_sha256') != sha:
        raise Refused('the parity receipt is a smoke run or not of this declaration')
    if parity['seeds'] != config['parity']['seeds']:
        raise Refused('the parity receipt is not the declared seed block')
    eq = config['equivalence']
    receipts = {s: json.loads((run_dir / f'equivalence/{eq[f"{s}_matchup"]}.json').read_text())
                for s in ('accel', 'stock')}
    accel_ident = (receipts['accel']['admission']['policies'].get(ACCEL) or {}).get('goodsettler_accel') or {}
    if accel_ident != parity['identities']['accel']:
        raise Refused('the equivalence run sealed a different accel identity than the parity run')
    if accel_ident.get('accel_binary_sha256') != config['runtime']['binary_sha256']:
        raise Refused('the accel binary is not the declared one')
    stock_ident = (receipts['stock']['admission']['policies'].get(STOCK) or {}).get('goodsettler') or {}
    if not stock_ident or stock_ident != parity['identities']['stock']:
        raise Refused('the equivalence run sealed a different PyTorch GoodSettler identity than the parity run')
    _, _, rescored = recheck_parity(config, parity, run_dir / 'parity/logs')
    if rescored != parity['result']:
        raise Refused('the parity receipt result does not recompute from its retained evidence')
    b = equivalence(config, receipts)
    both = rescored['verdict'] == 'PASS' and b['verdict'] == 'PASS'
    return {'kind': 'gs-accel-qualification-verdict', 'config_sha256': sha, 'verdict': 'PASS' if both else 'FAIL',
            'binary_sha256': accel_ident['accel_binary_sha256'],
            'accel_source_sha256': accel_ident['accel_source_sha256'], 'weights_sha256': accel_ident['weights_sha256'],
            'parity': rescored, 'equivalence': b,
            'record': None if not both else {'binary_sha256': accel_ident['accel_binary_sha256'], 'verdict': 'PASS',
                                             'accel_source_sha256': accel_ident['accel_source_sha256'],
                                             'parity_config_sha256': sha}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('parity')
    p.add_argument('config', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--admit-only', action='store_true')
    v = sub.add_parser('verdict')
    v.add_argument('config', type=Path)
    v.add_argument('run_dir', type=Path)
    v.add_argument('--out', type=Path)
    args = ap.parse_args(argv)
    try:
        if args.cmd == 'parity':
            return run_parity(args.config, args.out, args.workers, args.smoke, args.admit_only)
        result = verdict(args.config, args.run_dir)
    except (Refused, FileNotFoundError, FileExistsError, KeyError) as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    text = json.dumps(result, indent=2) + '\n'
    if args.out:
        from scripts.artifact_guard import refuse_existing
        refuse_existing(args.out)
        args.out.write_text(text)
        print(f'verdict sha256 {hashlib.sha256(text.encode()).hexdigest()}', file=sys.stderr)
    print(text)
    return 0 if result['verdict'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
