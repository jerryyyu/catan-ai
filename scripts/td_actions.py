"""Train the served value net on the position after every action our seat took, toward TD(lambda) targets.

Today's net learns only from end-of-turn positions, and only toward the game's result. This starts from it and adds the
positions inside turns. A decision row (``joint_pv_extract``) is the position a seat faces at its next decision, which is
the position its last action, the dice or another seat's move left it in; with the end-of-turn rows of the same games
that makes one chain per seat:

    own decisions of turn t, end of turn t, replies and discards during the others' turns, own decisions of turn t + 4 ...

The target of each position is the lambda-return along its seat's chain: the frozen starting net's value of the
positions that followed, closing on the result (``--target result`` gives the result itself, the control). Setup has no
targets worth bootstrapping from (the served net never saw it), so setup rows are left out.

Rows keep their true phase, roll and offer columns. The served net never saw those vary: ``joint_pv.make_net`` starts them
at zero weight, so the starting net's end-of-turn values are unchanged, and training may now use them. A seat must then
build mid-turn rows with their true phase instead of posing them as the end of a turn; plan ends stay as they are.

    python scripts/td_actions.py train --parts PARTS --root ROOT --served checkpoints/value-c02v --rows all --target td \\
        --run RUN --device mps
    python scripts/td_actions.py check --parts HELD --root ROOT --served checkpoints/value-c02v --run RUN --device mps
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402
import joint_pv_train as train  # noqa: E402
from joint_pv_heads import gap  # noqa: E402
from joint_pv_policy import advantage  # noqa: E402

LAMBDA = 0.95        # a position, so about 20 positions or three own turns; the policy's outcome weights use the same
END = len(jp.PHASES)  # the phase code of end-of-turn rows
FIRST = jp.PHASES.index('roll')


def chain(np, part, shard):
    """One part's decision rows and the same games' end-of-turn rows, each seat's positions in the order it met them."""
    with np.load(part) as z:
        a = {k: z[k] for k in ('x', 'win', 'game', 'seat', 'turn', 'phase', 'lineup')}
    keep = a['phase'] >= FIRST
    a = {k: v[keep] for k, v in a.items()}
    b = train.load_value(np, shard)
    with np.load(shard) as z:
        b.update(seat=z['seat'], turn=z['turn'], lineup=z['lineup'], win=z['y'])
    ours = np.unique(a['game'].astype(np.int64) * 4 + a['seat'])       # only seats whose decisions were recorded
    keep = np.isin(b['game'].astype(np.int64) * 4 + b['seat'], ours)
    b = {k: b[k][keep] for k in a if k != 'phase'} | {'phase': np.full(keep.sum(), END)}
    out = {k: np.concatenate([a[k], b[k]]) for k in a}
    # stable: decisions of one turn stay in the order they were made, and the end of a turn follows them
    order = np.lexsort((out['phase'] == END, out['turn'], out['seat'], out['game']))
    return {k: v[order] for k, v in out.items()}


def values(torch, np, net, x, device, batch=2048):
    out = []
    with torch.inference_mode():
        for s in range(0, len(x), batch):
            out.append(net.value(net.tokens(torch.from_numpy(x[s:s + batch].astype(np.float32)).to(device))).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def targets(np, d, value, kind):
    """What each position is taught: the result, or the lambda-return over its seat's later positions."""
    win = d['win'].astype(np.float64)
    return win if kind == 'result' else value + advantage(np, value, win, d['game'], d['seat'], LAMBDA)


def shard_of(root, part):
    return root / f'{part.stem.rsplit("-", 1)[0]}.npz'


def positions(torch, np, args, served, part):
    d = chain(np, part, shard_of(args.root, part))
    if args.rows == 'end':
        keep = d['phase'] == END
        d = {k: v[keep] for k, v in d.items()}
    d['before'] = values(torch, np, served, d['x'], args.device)
    d['target'] = targets(np, d, 1 / (1 + np.exp(-d['before'])), args.target)
    return d


def fit(args):
    import numpy as np
    import torch
    torch.manual_seed(args.seed)
    parts = sorted(args.parts.glob('*.npz'))
    args.run.mkdir(parents=True)
    served = jp.make_net(torch, args.served).to(args.device).eval()
    net = jp.make_net(torch, args.served).to(args.device).train()
    trained = [p for n, p in net.named_parameters() if not n.startswith(('p_', 'extra'))]   # the served net's own weights
    opt = torch.optim.AdamW(trained, lr=args.lr, weight_decay=.05)
    rng, step, rows = np.random.default_rng(args.seed), 0, 0
    for k, i in enumerate(rng.permutation(len(parts))):
        d = positions(torch, np, args, served, parts[i])
        order = rng.permutation(len(d['target']))
        for s in range(0, len(order), args.batch):
            b = order[s:s + args.batch]
            done = (k + s / len(order)) / len(parts)
            for g in opt.param_groups:
                g['lr'] = args.lr * max(min(1, (step + 1) / 100) * .5 * (1 + math.cos(math.pi * done)), .01)
            logit = net.value(net.tokens(torch.from_numpy(d['x'][b].astype(np.float32)).to(args.device)))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, torch.from_numpy(d['target'][b].astype(np.float32)).to(args.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.)
            opt.step()
            step, rows = step + 1, rows + len(b)
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.run / 'net.pt')
    (args.run / 'log.json').write_text(json.dumps({
        'args': {k: str(v) for k, v in vars(args).items()}, 'parts': [p.name for p in parts], 'rows': rows, 'steps': step}))


def check(args):
    """Log loss against the result on games neither net saw, new minus served, by the kind of position (95% interval)."""
    import numpy as np
    import torch
    trained_on = json.loads((args.run / 'log.json').read_text())['parts']
    parts = sorted(args.parts.glob('*.npz'))
    if {p.name for p in parts} & set(trained_on):
        raise ValueError('a held-out part was trained on')
    served = jp.make_net(torch, args.served).to(args.device).eval()
    net = jp.make_net(torch).to(args.device).eval()
    net.load_state_dict(torch.load(args.run / 'net.pt', weights_only=True))
    rows = {k: [] for k in ('new', 'served', 'phase', 'game', 'lineup')}
    for part in parts:
        d = chain(np, part, shard_of(args.root, part))
        for name, n in (('new', net), ('served', served)):
            v = values(torch, np, n, d['x'], args.device)
            rows[name].append(np.logaddexp(0, v) - d['win'] * v)
        for k in ('phase', 'game', 'lineup'):
            rows[k].append(d[k])
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    a, b = ({**{k: rows[k] for k in ('phase', 'game')}, 'ce': rows[n]} for n in ('new', 'served'))
    out = {('end of turn' if k == END else jp.PHASES[k]): {'positions': int((rows['phase'] == k).sum()),
                                                           'served': float(rows['served'][rows['phase'] == k].mean()),
                                                           'change': gap(np, a, b, 'ce', k)}
           for k in np.unique(rows['phase'])}
    (args.run / 'check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    t, c = sub.add_parser('train'), sub.add_parser('check')
    for p in (t, c):
        for name in ('parts', 'root', 'run'):
            p.add_argument(f'--{name}', type=Path, required=True)
        p.add_argument('--served', required=True)
        p.add_argument('--device', required=True)
    t.add_argument('--rows', choices=['end', 'all'], required=True)
    t.add_argument('--target', choices=['result', 'td'], required=True)
    t.add_argument('--batch', type=int, default=4096)
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    {'train': fit, 'check': check}[args.do](args)


if __name__ == '__main__':
    main()
