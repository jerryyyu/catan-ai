"""Does a larger policy on the frozen served value net help? Same decisions, order, passes and schedule for every size.

    python scripts/joint_pv_size.py --data A --val VAL --served checkpoints/value-c02v --run RUN --parts 75 \\
        --arms H2 W256 L320 D6

Plain labels (P's loss). The head learning rate scales as 1e-3 x sqrt(128 / width). Reports trained parameters, held-out
loss and agreement by phase, the same on a sample of the training parts, each size's difference to H2 clustered by game,
and one root decision's latency on one CPU thread.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402
import joint_pv_heads as heads  # noqa: E402
import joint_pv_train as train  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--val', type=Path, required=True)
    ap.add_argument('--served', required=True)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', required=True, choices=sorted(set(jp.HEAD_SHAPES) - {'H1'}))
    ap.add_argument('--parts', type=int, required=True)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--group', type=int, default=3)
    ap.add_argument('--seed', type=int, default=28000)
    ap.add_argument('--device', default='mps')
    args = ap.parse_args(argv)
    if args.arms[0] != 'H2':
        raise SystemExit('H2 runs first: every other size is compared with it')
    import numpy as np
    import torch
    args.run.mkdir(parents=True)
    rows = train.inventory([args.data, args.val])
    val = [p for p in rows if p.parent == args.val]
    every = [p for p in rows if p.parent == args.data]
    files = sorted(every[i] for i in np.random.default_rng(args.seed).permutation(len(every))[:args.parts])
    counts = [rows[p] for p in files]
    out = {'args': {k: str(v) for k, v in vars(args).items()}, 'decisions': sum(counts), 'arms': {}}
    print(json.dumps({'decisions': sum(counts), 'parts': len(files), 'held_out': sum(rows[p] for p in val)}), flush=True)
    scored, x = {}, train.load_part(np, val[0])['x'][1000]
    for arm in args.arms:
        args.lr_head, args.lr_trunk = 1e-3 * (128 / jp.HEAD_SHAPES[arm][1]) ** .5, 0.
        net, info = heads.fit(torch, np, arm, args.served, files, counts, args)
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'arch': arm}, args.run / f'{arm}.pt')
        scored[arm] = heads.score(torch, np, net, val, args.device)
        seen = heads.score(torch, np, net, files[:4], args.device)
        row = {**info, 'lr': args.lr_head, **heads.summary(np, scored[arm]),
               'training_sample': {'top1': float(seen['hit'].mean()), 'ce': float(seen['ce'].mean())},
               'latency_ms': heads.latency(torch, np, {arm: net}, args.served, x)[arm]}
        if arm != 'H2':
            row['minus_H2'] = {'ce': heads.gap(np, scored[arm], scored['H2'], 'ce'),
                               'top1': heads.gap(np, scored[arm], scored['H2'], 'hit')}
        out['arms'][arm] = row
        (args.run / 'report.json').write_text(json.dumps(out, indent=1))
        print(json.dumps({arm: row}), flush=True)


if __name__ == '__main__':
    main()
