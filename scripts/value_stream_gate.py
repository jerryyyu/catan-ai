"""Offline gate of a trained run dir (``--candidate-run``) against the declaration's init net, streaming test rows.

The learning loop's ``gate_value`` stage (docs/LEARNING_LOOP.md, #532): the candidate is ``<run>/<arm>.pt`` written
by ``value_arms.py --stream`` under this exact declaration (byte-equal config, not a smoke, its receipt's model
sha256 and exactly-once coverage present); the control is the declaration's pinned ``init`` checkpoint (the best
seat's value net). Both score the same test rows: every row of the ``test`` split of every gated root, read one
verified shard at a time (``row_stream.read_shard``), so memory is the predictions only. Each root's seal must
equal the seal the candidate's checkpoint recorded (a cycle's uncommitted root stays bound by its training pin).

``gate.tests`` (machine-readable; the loop template renders these keys):

* ``roots``: root names (default: the declaration's ``new_root``);
* ``lineups``: optional lineup names, matched to the producer's per-row ``lineup`` code (declaration order);
* ``auc_lcb_gt`` (the paired AUC difference's one-sided 1st-percentile lower bound must exceed it) or
  ``auc_point_gt`` (the point difference must exceed it).

``value_arms_gate.paired_auc`` pairs the nets (game-clustered bootstrap, 1,000 resamples, seed 31); games are keyed by
(root, game id). Reported, never gated: per root and lineup, mean predicted vs realised win rate, Brier and log loss.
PASS only if every test passes; a smoke (``--max-shards``) never passes.

    value_v3_gate.py --config experiments/loop/c01/loop-c01-value.json --runs ~/catan-rank \\
        --candidate-run ~/catan-rank/loop-c01-value-a1 --out ~/catan-rank/loop-c01-value-a1/gate-a1.json
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from scripts import arch_bakeoff as ab
from scripts import row_stream as rs
from scripts import value_arms as va
from scripts import value_stream as vs
from scripts.value_arms_gate import BOOT_SEED, PCT, RESAMPLES, paired_auc


def candidate_arm(cfg):
    gate = cfg.get('gate') or {}
    if gate.get('candidate'):
        return gate['candidate']
    if len(cfg['arms']) != 1:
        raise ValueError('gate.candidate must name the arm when the declaration has several')
    return next(iter(cfg['arms']))


def build_net(torch, saved):
    if saved.get('encoder') == 'v3':
        from scripts import tiles_v3
        net = tiles_v3.make_net_v3(torch, size=saved.get('size'))
    else:
        net = ab.make_net(torch, 'tiles', ab.layout(), size=saved.get('size'), phase=any('phase' in k for k in saved['state']))
    net.load_state_dict(saved['state'])
    return net.eval()


def load_candidate(torch, cfg, arm, run, smoke):
    pt, receipt = Path(run) / f'{arm}.pt', Path(run) / f'{arm}-train.json'
    if not pt.exists() or not receipt.exists():
        raise ValueError(f'{run}: no {arm}.pt and {arm}-train.json (not a finished run)')
    saved = torch.load(pt, weights_only=False, map_location='cpu')
    rec = json.loads(receipt.read_text())
    digest = va.sha256(pt)
    if saved.get('value_arm') != arm or saved.get('config') != cfg:
        raise ValueError(f'{pt} was not trained as {arm} under this declaration')
    if saved.get('smoke') and not smoke:
        raise ValueError(f'{pt} is a smoke checkpoint')
    if rec.get('model_sha256') != digest:
        raise ValueError(f'{receipt} does not bind {pt}')
    cov = (saved.get('stream') or {}).get('coverage')
    if not cov or not all(c.get('exactly_once') for c in cov):
        raise ValueError(f'{pt}: no exactly-once coverage proof (not a --stream run)')
    return saved, digest


def gated_roots(cfg, tests):
    names = []
    for name, t in tests.items():
        roots = t.get('roots') or ([cfg['new_root']['name']] if cfg.get('new_root') else None)
        if not roots:
            raise ValueError(f'gate test {name}: no roots and no new_root')
        if 'auc_lcb_gt' not in t and 'auc_point_gt' not in t:
            raise ValueError(f'gate test {name}: declare auc_lcb_gt or auc_point_gt')
        names += [r for r in roots if r not in names]
    return names


def verdict(tests, parts):
    checks = {}
    for name, t in tests.items():
        p = parts.get(name)
        if p is None:
            checks[name] = None
        elif 'auc_lcb_gt' in t:
            checks[name] = bool(p['lcb_1pct'] > t['auc_lcb_gt'])
        else:
            checks[name] = bool(p['diff'] > t['auc_point_gt'])
    return checks, (None if None in checks.values() else all(checks.values()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--candidate-run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-shards', type=int, default=None, help='smoke only (per root); never passes')
    args = parser.parse_args(argv)
    import torch
    cfg = json.loads(args.config.read_text())
    smoke = bool(args.max_shards)
    tests = (cfg.get('gate') or {}).get('tests') or {}
    if not tests:
        raise ValueError('the declaration has no gate.tests')
    if not cfg.get('init'):
        raise ValueError('--candidate-run compares against the declaration\'s pinned init net; none declared')
    device = ab.device_of(torch, args.device)
    arm = candidate_arm(cfg)
    saved, cand_sha = load_candidate(torch, cfg, arm, args.candidate_run, smoke)
    control = va.load_init(torch, cfg, args.runs)
    if control.get('encoder', 'v2') != saved.get('encoder', 'v2'):
        raise ValueError('candidate and init read different encoders; this gate pairs them on the same rows')
    nets = {'candidate': (build_net(torch, saved).to(device), saved),
            'control': (build_net(torch, control).to(device), control)}
    names = gated_roots(cfg, tests)
    recorded = saved.get('train') or {}
    pins = {n: recorded[n]['seal_sha256'] for n in names if n in recorded and recorded[n].get('seal_sha256')}
    roots = rs.bind_roots(cfg, args.runs, names, pins)
    view = vs.row_view({'encoder': saved.get('encoder', 'v2')})
    scored = {}
    for ri, name in enumerate(names):
        root = roots[name]
        keys = root.shards('test')[:args.max_shards] if smoke else root.shards('test')
        cols = {k: [] for k in ('p_candidate', 'p_control', 'y', 'game', 'lineup', 'seat')}
        lineups = list((json.loads((rs.ROOT / 'experiments' / rs.declared_roots(cfg)[name]['declaration'])
                                   .read_text()).get('lineups') or {}))
        for key in keys:
            arrays = rs.read_shard(root, key, 'test')
            x = view(arrays)
            rows = np.arange(len(x))
            for role, (net, ck) in nets.items():
                p, _ = ab.score(torch, net, 'tiles', x, rows, ck['mean'].to(device), ck['sd'].to(device), device)
                cols[f'p_{role}'].append(p)
            cols['y'].append(arrays['y'].astype(np.float64))
            cols['game'].append(arrays['game'].astype(np.int64) + (ri << 40))
            cols['lineup'].append(arrays.get('lineup', np.full(len(x), 255, np.uint8)))
            cols['seat'].append(arrays.get('seat', np.full(len(x), -1, np.int8)))
        if not cols['y']:
            raise ValueError(f'{name}: no test rows')
        scored[name] = {k: np.concatenate(v) for k, v in cols.items()}
        scored[name]['lineups'] = lineups
    parts, reported = {}, {}
    for tname, t in tests.items():
        pick = {k: [] for k in ('p_candidate', 'p_control', 'y', 'game')}
        for name in t.get('roots') or [cfg['new_root']['name']]:
            s = scored[name]
            mask = np.ones(len(s['y']), bool)
            if t.get('lineups'):
                unknown = [lu for lu in t['lineups'] if lu not in s['lineups']]
                if unknown:
                    raise ValueError(f'gate test {tname}: {name} declares no lineups {unknown}')
                mask = np.isin(s['lineup'], [s['lineups'].index(lu) for lu in t['lineups']])
            for k in pick:
                pick[k].append(s[k][mask])
        cat = {k: np.concatenate(v) for k, v in pick.items()}
        if not len(cat['y']):
            raise ValueError(f'gate test {tname}: no rows')
        parts[tname] = {**paired_auc(cat['p_candidate'], cat['p_control'], cat['y'], cat['game']),
                        'roots': t.get('roots') or [cfg['new_root']['name']], 'lineups': t.get('lineups')}
    for name, s in scored.items():
        by = {}
        for code in np.unique(s['lineup']):
            m = s['lineup'] == code
            label = s['lineups'][code] if code < len(s['lineups']) else 'none'
            by[label] = {'rows': int(m.sum()), 'realised': float(s['y'][m].mean()),
                         **{f'predicted_{r}': float(s[f'p_{r}'][m].mean()) for r in ('candidate', 'control')},
                         **{f'brier_{r}': float(((s[f'p_{r}'][m] - s['y'][m]) ** 2).mean()) for r in ('candidate', 'control')},
                         **{f'log_loss_{r}': ab.log_loss(s[f'p_{r}'][m], s['y'][m]) for r in ('candidate', 'control')}}
        reported[name] = {'rows': int(len(s['y'])), 'shards': len(roots[name].shards('test')), 'by_lineup': by}
    checks, passed = verdict(tests, parts)
    out = {'kind': 'value-candidate-run-gate', 'declaration_sha256': va.sha256(args.config),
           'script_sha256': va.sha256(__file__), 'candidate_run': str(args.candidate_run),
           'candidate': {'arm': arm, 'model_sha256': cand_sha}, 'control': {'init': cfg['init']},
           'roots': {n: r.record() for n, r in roots.items()}, 'parts': parts, 'reported': reported,
           'checks': checks, 'pass': None if smoke else passed, 'smoke': smoke,
           'bar': {'tests': tests, 'resamples': RESAMPLES, 'seed': BOOT_SEED, 'lower_percentile': PCT},
           'device': str(device), 'provenance': va.provenance()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({'checks': checks, 'pass': out['pass']}, indent=1))
    return out


if __name__ == '__main__':
    main()
