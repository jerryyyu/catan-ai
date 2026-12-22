"""Does a value net overrate what our bot chooses? Its predictions against the results, on recorded games.

    choices     the value search gave each plan it chose (stored in the search records), by table: predicted minus won, and
                how much of a plan's claimed gain over ending the turn at once came true (slope 1 = all of it)
    positions   the net's value of positions inside turns (``joint_pv_extract`` rows), scored as search scores them, posed
                as the end of a turn: predicted minus won and the calibration slope, by kind of decision

Use a net that did not train on the games. Intervals are 95%, clustered by game.

    python scripts/value_honesty.py choices --root ROOT --shards test-0000 test-0001
    python scripts/value_honesty.py positions --parts PARTS --net checkpoints/value-c01vm
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

TABLES = ('self', 'gs3', 'mix_2v2')
PER_PHASE = 500      # positions of each kind taken from each part


def mean(np, d, game):
    """(mean, 95% half-width) of ``d``, clustered by game."""
    _, at = np.unique(game, return_inverse=True)
    total, size = np.bincount(at, d), np.bincount(at)
    m, n = total.sum() / size.sum(), len(size)
    return float(m), float(1.96 * np.sqrt(((total - m * size) ** 2).sum() * n / max(n - 1, 1)) / size.sum())


def kept(np, base, gain, won, game):
    """Slope (and 95% half-width) of won - base on the claimed gain: the share of the claim that came true."""
    x = np.c_[np.ones(len(gain)), gain]
    inv = np.linalg.inv(x.T @ x)
    b = inv @ x.T @ (won - base)
    _, at = np.unique(game, return_inverse=True)
    u = (won - base - x @ b)[:, None] * x
    s = np.stack([np.bincount(at, u[:, j]) for j in (0, 1)], 1)
    return float(b[1]), float(1.96 * np.sqrt((inv @ (s.T @ s) @ inv)[1, 1]))


def calibration(np, logit, won):
    """Logistic slope of the result on the logit (1 = calibrated, 0 = no information)."""
    a, b = np.log(won.mean() / (1 - won.mean())), 0.
    for _ in range(40):
        q = 1 / (1 + np.exp(-np.clip(a + b * logit, -30, 30)))
        w = q * (1 - q) + 1e-9
        h = np.array([[w.sum() + 1e-3, (w * logit).sum()], [(w * logit).sum(), (w * logit ** 2).sum() + 1e-3]])
        step = np.clip(np.linalg.solve(h, [(won - q).sum(), ((won - q) * logit).sum()]), -1, 1)
        a, b = a + step[0], b + step[1]
    return float(b)


def read_choices(np, root, shard):
    """[game, table, plans, P(chosen), P(end the turn now), acted, won] of every plan search chose itself."""
    with np.load(root / f'{shard}.npz') as z:
        won = {(int(g), int(s)): int(y) for g, s, y in zip(z['game'], z['seat'], z['y'])}
    with gzip.open(root / f'{shard}.games.jsonl.gz', 'rt') as f:
        table = {g['seed']: TABLES.index(g['lineup']) for g in map(json.loads, f)}
    out = []
    with gzip.open(root / 'search' / f'{shard}.jsonl.gz', 'rt') as f:
        for r in map(json.loads, f):
            if r['kind'] != 'plan' or r.get('overridden') or r['chosen'] is None or (r['game'], r['seat']) not in won:
                continue
            raw = [np.nan if p['raw'] is None else float(p['raw']) for p in r['plans']]
            end = [v for v, p in zip(raw, r['plans']) if not p['plan']]
            if not np.isnan(raw[r['chosen']]):
                out.append((r['game'], table[r['game']], len(raw), raw[r['chosen']], end[0] if end else np.nan,
                            r['action']['type'] != 'end_turn', won[r['game'], r['seat']]))
    a = np.array(out, np.float64)
    a[:, 3:5] = 1 / (1 + np.exp(-np.clip(a[:, 3:5], -30, 30)))
    return a


def choices(args):
    import numpy as np
    a = np.concatenate([read_choices(np, args.root, s) for s in args.shards])
    game, table, plans, chosen, end, acted, won = a.T
    out = {}
    for k, name in enumerate(TABLES):
        alone, some = (table == k) & (plans == 1), (table == k) & (plans > 1) & np.isfinite(end)
        moved = some & (acted == 1)
        if moved.sum() and alone.sum():
            out[name] = {'decisions': int(some.sum()), 'no choice: predicted - won': mean(np, (chosen - won)[alone], game[alone]),
                         'chosen: predicted - won': mean(np, (chosen - won)[some], game[some]),
                         'claimed gain when acting': mean(np, (chosen - end)[moved], game[moved]),
                         'share of the claim that came true': kept(np, end[moved], (chosen - end)[moved], won[moved], game[moved])}
    print(json.dumps(out, indent=1))


def positions(args):
    import numpy as np
    import torch
    import joint_pv as jp
    net, rng, rows = jp.make_net(torch, args.net).eval(), np.random.default_rng(0), []
    for part in sorted(args.parts.glob('*.npz')):
        with np.load(part) as z:
            phase = z['phase']
            k = np.sort(np.concatenate([rng.permutation(np.flatnonzero(phase == p))[:PER_PHASE] for p in np.unique(phase)]))
            x, info = z['x'][k].astype(np.float32), np.c_[z['game'][k], z['lineup'][k], phase[k], z['win'][k]]
        with torch.inference_mode():   # columns the net never saw vary have zero weight: every row reads as a turn's end
            v = np.concatenate([net.value(net.tokens(torch.from_numpy(x[s:s + 256]))).numpy() for s in range(0, len(x), 256)])
        rows.append(np.c_[info, v])
    game, table, phase, won, v = np.concatenate(rows).astype(np.float64).T
    out = {}
    for t in np.unique(table):
        for p in np.unique(phase):
            m = (table == t) & (phase == p)
            if m.sum() > 300:
                out[f'{TABLES[int(t)]} {jp.PHASES[int(p)]}'] = {
                    'positions': int(m.sum()), 'predicted - won': mean(np, (1 / (1 + np.exp(-v)) - won)[m], game[m]),
                    'slope': calibration(np, v[m], won[m])}
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    c, p = sub.add_parser('choices'), sub.add_parser('positions')
    c.add_argument('--root', type=Path, required=True)
    c.add_argument('--shards', nargs='+', required=True)
    p.add_argument('--parts', type=Path, required=True)
    p.add_argument('--net', required=True)
    args = ap.parse_args(argv)
    {'choices': choices, 'positions': positions}[args.do](args)


if __name__ == '__main__':
    main()
