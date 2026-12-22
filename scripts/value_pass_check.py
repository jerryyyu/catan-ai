"""Offline check of the second-pass nets against c02v, and the choice of at most one for a screen.

``score``: validation and test log loss of every net beside the reference on the same rows, read one shard at a time.
``finalists``: print the nets that need a changed-move report (arm F and the polish pass taken, if validation keeps them).
``choose``: apply the rule declared in experiments/valtargets/second-pass.json to those losses and the changed-move
reports of ``value_decision_gate.py``. Writes the decision with the reason for each net; names no net when none qualifies.
Nothing else in the repo pairs several nets on log loss in one read (``value_stream_gate.py`` takes one net and gates AUC).

    value_pass_check.py score --rule RULE --config C --runs RUNS --reference PT --net NAME=PT ... --out score.json
    value_pass_check.py choose --rule RULE --score score.json --moves NAME=REPORT.json ... --out choice.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import row_stream as rs  # noqa: E402

DRAWS, SEED = 2000, 31
GS = 'gs3'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gain(p_ref, p_new, y, game, draws=DRAWS, seed=SEED):
    """Mean log-loss reduction of ``p_new`` with a one-sided 99% bound, resampled by game."""
    def loss(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    d = loss(p_ref) - loss(p_new)
    _, inv = np.unique(game, return_inverse=True)
    total, count = np.bincount(inv, d), np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(total), len(total)), minlength=len(total))
        boot.append((w @ total) / (w @ count))
    return {'loss_ref': float(loss(p_ref).mean()), 'loss': float(loss(p_new).mean()), 'gain': float(d.mean()),
            'lcb99': float(np.percentile(boot, 1)), 'rows': len(y), 'games': len(total)}


def score(args):
    import torch
    import arch_bakeoff as ab
    import value_stream as vs
    from value_stream_gate import build_net
    cfg = json.loads(args.config.read_text())
    device = ab.device_of(torch, args.device)
    paths = {'reference': args.reference, **dict(n.split('=', 1) for n in args.net)}
    nets, record = {}, {}
    for name, path in paths.items():
        saved = torch.load(path, weights_only=False, map_location='cpu')
        if name != 'reference' and (saved['value_arm'] != name or (saved['smoke'] and not args.max_shards)):
            raise ValueError(f'{path} is not the full net {name}')
        if saved.get('encoder') != 'v3':
            raise ValueError(f'{path}: not an encoder-v3 net')
        nets[name] = build_net(torch, saved).to(device), saved['mean'].to(device), saved['sd'].to(device)
        record[name] = {'pt_sha256': sha256(path), 'value_arm': saved['value_arm']}
    selection = list(cfg['selection'])
    names = [*selection, *(r for r in args.also if r not in selection)]
    pins = {n: s for n, s in ((n, (rs.declared_roots(cfg)[n].get('pin') or {}).get('done_sha256')) for n in names) if s}
    roots = rs.bind_roots(cfg, args.runs, names, pins)
    view = vs.row_view({'encoder': 'v3'})
    cols = {}

    def add(part, ri, name, arrays, mask):
        x = view(arrays)[mask]
        if not len(x):
            return
        c = cols.setdefault(part, {k: [] for k in ('y', 'game', 'gs', *nets)})
        c['y'].append(arrays['y'][mask].astype(np.float64))
        c['game'].append(arrays['game'][mask].astype(np.int64) + (ri << 40))
        lineups = vs.lineup_names(cfg, name)
        code = lineups.index(GS) if GS in lineups else -1
        c['gs'].append(arrays['lineup'][mask] == code if 'lineup' in arrays else np.zeros(len(x), bool))
        for k, (net, mean, sd) in nets.items():
            c[k].append(ab.score(torch, net, 'tiles', x, np.arange(len(x)), mean, sd, device)[0])

    for ri, name in enumerate(names):
        root = roots[name]
        chosen = name in selection
        for split in (('train', 'test') if chosen else ('test',)):
            keys = root.shards(split)
            if split == 'train':   # the validation games are each block's last ones: read from the end until they stop
                keys = list(reversed(keys))
            for key in (keys[:args.max_shards] if split == 'test' else keys):
                arrays = rs.read_shard(root, key, split)
                if split == 'test':
                    add('test' if chosen else 'older_test', ri, name, arrays, np.ones(len(arrays['y']), bool))
                    continue
                mask = rs.validation_mask(root, cfg, arrays['game'])
                if not mask.any():
                    break
                add('validation', ri, name, arrays, mask)
    out = {'rule_sha256': sha256(args.rule), 'config_sha256': sha256(args.config), 'nets': record,
           'smoke': bool(args.max_shards), 'parts': {}}
    for part, c in cols.items():
        c = {k: np.concatenate(v) for k, v in c.items()}
        out['parts'][part] = {'games': int(len(np.unique(c['game']))), 'nets': {
            k: {'all': gain(c['reference'], c[k], c['y'], c['game']),
                **({'gs': gain(c['reference'][c['gs']], c[k][c['gs']], c['y'][c['gs']], c['game'][c['gs']])} if c['gs'].any() else {})}
            for k in nets if k != 'reference'}}
    write(args.out, out)


def survivors(rule, parts):
    """Validation steps of the rule: (nets still in, polish pass or None, {net: why it is out})."""
    r, why = rule['rule'], {}
    val = parts['validation']['nets']
    alive = [n for n in rule['nets'] if n in val]
    for n in rule['nets']:
        if n not in val:
            why[n] = 'not trained'
    for n in list(alive):
        if not (val[n]['all']['gain'] > 0 and val[n]['gs']['gain'] > 0):
            why[n] = 'validation loss is not lower than c02v overall and at GoodSettler tables'
            alive.remove(n)
    passes = [n for n in alive if '-e' in n]
    polish = None
    if passes:
        best = max(val[n]['gs']['gain'] for n in passes)
        polish = max((n for n in passes if val[n]['gs']['gain'] >= r['late_share'] * best), key=lambda n: int(n.rsplit('-e', 1)[1]))
        for n in passes:
            if n != polish:
                why[n] = f'{polish} is the polish pass taken'
    return [n for n in alive if n not in passes or n == polish], polish, why


def decide(rule, parts, moves):
    """(chosen net or None, polish pass or None, {net: why})."""
    r, test = rule['rule'], parts['test']['nets']
    alive, polish, why = survivors(rule, parts)
    if set(alive) - set(moves):
        raise ValueError(f'no changed-move report for {sorted(set(alive) - set(moves))}')
    ready = []
    for n in alive:
        a, g, m = test[n]['all'], test[n]['gs'], moves[n]
        low = min(a['gain'], g['gain'])
        if not (a['lcb99'] > 0 and g['lcb99'] > 0):
            why[n] = 'test loss is not clearly lower overall and at GoodSettler tables'
        elif m < r['min_moves']:
            why[n] = 'changes too few moves for a screen to see'
        elif low >= r['full_gain'] or (low >= r['small_gain'] and m >= r['many_moves']):
            why[n] = 'qualifies'
            ready.append(n)
        else:
            why[n] = 'test loss is lower, but by too little for the moves it changes'
    if len(ready) == 2:
        x, y = sorted(ready, key=lambda n: -test[n]['gs']['gain'])
        near = test[x]['gs']['gain'] - test[y]['gs']['gain'] <= r['close']
        return (max(ready, key=lambda n: moves[n]) if near else x), polish, why
    return (ready[0] if ready else None), polish, why


def choose(args):
    rule, scored = json.loads(args.rule.read_text()), json.loads(args.score.read_text())
    if scored['rule_sha256'] != sha256(args.rule):
        raise ValueError('the scores were made under another rule file')
    moves, bound = {}, {}
    for item in args.moves:
        name, path = item.split('=', 1)
        rep = json.loads(Path(path).read_text())
        if rep['b']['pt_sha256'] != scored['nets'][name]['pt_sha256'] or rep['a']['pt_sha256'] != scored['nets']['reference']['pt_sha256']:
            raise ValueError(f'{path} compares other nets')
        moves[name], bound[name] = rep['summary']['flip_rate']['mean'], sha256(path)
    chosen, polish, why = decide(rule, scored['parts'], moves)
    write(args.out, {'chosen': None if scored['smoke'] else chosen, 'would_choose': chosen, 'smoke': scored['smoke'],
                     'polish_pass': polish, 'why': why, 'moves_changed': moves, 'score_sha256': sha256(args.score),
                     'moves_sha256': bound, 'rule_sha256': sha256(args.rule)})


def finalists(args):
    print(' '.join(survivors(json.loads(args.rule.read_text()), json.loads(args.score.read_text())['parts'])[0]))


def write(path, out):
    with Path(path).open('x') as handle:
        json.dump(out, handle, indent=1)
    print(json.dumps(out, indent=1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('score', 'finalists', 'choose'))
    parser.add_argument('--rule', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--runs', type=Path)
    parser.add_argument('--reference')
    parser.add_argument('--net', action='append', default=[], metavar='NAME=PT')
    parser.add_argument('--also', nargs='*', default=[], help='older roots whose test rows are reported')
    parser.add_argument('--score', type=Path)
    parser.add_argument('--moves', action='append', default=[], metavar='NAME=REPORT')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-shards', type=int, default=None, help='smoke only: test shards per root; never chooses')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    {'score': score, 'finalists': finalists, 'choose': choose}[args.mode](args)


if __name__ == '__main__':
    main()
