"""Train the served value net on the position after every action our seat took, toward TD(lambda) targets.

Today's net learns only from end-of-turn positions, and only toward the game's result. This starts from it and adds the
positions inside turns. A decision row (``joint_pv_extract``) is the position a seat faces at its next decision, which is
the position its last action, the dice or another seat's move left it in. With the end-of-turn rows of the same games
that makes one chain per seat:

    own decisions of turn t, end of turn t, replies and discards during the others' turns, own decisions of turn t + 4 ...

Each row says which moment it is (``turn_phase``): an own decision is ACT, a turn's end END, as served. After a refused
offer the seat waits in another's turn; that position is the reply row without the offer, so a WAIT row is made from
every refusal. Seats whose decisions were not recorded (GoodSettler) keep their end-of-turn rows, as in c02v's training.

The target of each position is the lambda-return along its seat's chain: the frozen starting net's value of the
positions that followed, closing on the result (``--target result`` gives the result itself, the control). Setup rows are
left out: the served net never saw setup, so there is nothing to bootstrap from.

Plan search scores ends of turns, so those must not get worse. They carry half of the loss (``END_SHARE``) however few
they are, and ``check`` holds them to ``END_BAR`` on every seat's end-of-turn rows of the held-out shards.

    td_actions.py train  --parts PARTS --root ROOT --served checkpoints/value-c02v --rows all --target td --run RUN --device mps
    td_actions.py check  --parts HELD --root ROOT --served checkpoints/value-c02v --run RUN --device mps --end-shards test-0000 ...
    td_actions.py export --served checkpoints/value-c02v --run RUN --name c02a
"""
from __future__ import annotations

import argparse
import hashlib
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
from joint_pv_policy import advantage  # noqa: E402
import turn_phase as tp  # noqa: E402

LAMBDA = 0.95        # a position, so about 20 positions or three own turns; the policy's outcome weights use the same
END, WAIT = len(jp.PHASES), len(jp.PHASES) + 1      # phase codes of end-of-turn rows and of waiting after a refusal
NAMES = (*jp.PHASES, 'end of turn', 'waiting')
FIRST, ACTIONS = jp.PHASES.index('roll'), jp.PHASES.index('actions')
END_SHARE = 0.5
END_BAR = 0.0003     # most log loss the end of a turn may lose, at the upper end of a one-sided 99% bound


def sources(folder, root):
    """{part: its producer shard} for a finished extraction (``joint_pv_train.inventory``: sealed, every byte checked),
    refused unless the root's own seal names the very replays each part was made from and the shard's exact bytes. The
    two hosts' roots share shard names, so a name proves nothing."""
    from joint_pv_extract import file_sha256
    seal = json.loads((root / 'DONE.json').read_text())['shard_files_sha256']
    out, good = {}, set()
    for part in train.inventory([folder]):
        name = part.stem.rsplit('-', 1)[0]
        made_from = json.loads(part.with_suffix('.json').read_text())['source']['replays.jsonl.gz']
        if seal.get(name, {}).get('replays.jsonl.gz') != made_from:
            raise ValueError(f'{part}: not made from {root}')
        if name not in good:
            sealed_shard(root, name, seal, file_sha256)
            good.add(name)
        out[part] = root / f'{name}.npz'
    return out


def sealed_shard(root, name, seal, file_sha256):
    for kind in ('npz', 'json'):
        if file_sha256(root / f'{name}.{kind}') != seal[name][kind]:
            raise ValueError(f'{root / name}.{kind} differs from its seal')


def apart(np, trained, games, what):
    """Refuse held-out rows of a game the net was trained on, whatever file they came in."""
    both = np.intersect1d(trained, games)
    if len(both):
        raise ValueError(f'{what}: {len(both)} games were trained on')


def chain(np, part, shard):
    """One part's decision rows and the same games' end-of-turn rows, each seat's positions in the order it met them."""
    with np.load(part) as z:
        a = {k: z[k] for k in ('x', 'win', 'game', 'seat', 'turn', 'phase', 'lineup')}
        refused = z['played'] == jp.REJECT
    keep = a['phase'] >= FIRST
    a, refused = {k: v[keep] for k, v in a.items()}, refused[keep]
    acting = np.flatnonzero(a['phase'] == ACTIONS)
    a['x'][acting] = tp.pose(a['x'][acting], tp.ACT)
    w = {k: v[refused] for k, v in a.items()}
    w['x'], w['phase'] = tp.pose(w['x'], tp.WAIT), np.full(refused.sum(), WAIT)
    a['order'], w['order'] = np.arange(len(refused)) * 2, np.flatnonzero(refused) * 2 + 1
    b = train.load_value(np, shard)
    with np.load(shard) as z:
        b.update(seat=z['seat'], turn=z['turn'], lineup=z['lineup'], win=z['y'])
    missing = np.setdiff1d(a['game'], b['game'])
    if len(missing):
        raise ValueError(f'{part}: {len(missing)} of its games are not in {shard}')
    keep = np.isin(b['game'], np.unique(a['game']))
    b['phase'], b['order'] = np.full(len(keep), END), np.zeros(len(keep), np.int64)
    out = {k: np.concatenate([a[k], w[k], b[k][keep]]) for k in a}
    # decisions of one turn stay in the order they were made, and the end of a turn follows them
    order = np.lexsort((out['order'], out['phase'] == END, out['turn'], out['seat'], out['game']))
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


def positions(torch, np, args, served, part, shard):
    d = chain(np, part, shard)
    if args.rows == 'end':
        keep = d['phase'] == END
        d = {k: v[keep] for k, v in d.items()}
    d['before'] = values(torch, np, served, d['x'], args.device)
    d['target'] = targets(np, d, 1 / (1 + np.exp(-d['before'])), args.target)
    return d


def shares(np, end):
    """Weights of one batch, mean 1: its ends of turns carry ``END_SHARE`` of the loss (all of it when alone)."""
    n = int(end.sum())
    if n in (0, len(end)):
        return np.ones(len(end), np.float32)
    return np.where(end, END_SHARE * len(end) / n, (1 - END_SHARE) * len(end) / (len(end) - n)).astype(np.float32)


def fit(args):
    import numpy as np
    import torch
    torch.manual_seed(args.seed)
    origin = pinned(args.served)
    source = sources(args.parts, args.root)
    parts, games = sorted(source), []
    args.run.mkdir(parents=True)
    served = jp.make_net(torch, args.served).to(args.device).eval()
    net = jp.make_net(torch, args.served).to(args.device).train()
    trained = [p for n, p in net.named_parameters() if not n.startswith(('p_', 'extra'))]   # the served net's own weights
    opt = torch.optim.AdamW(trained, lr=args.lr, weight_decay=.05)
    rng, step, rows = np.random.default_rng(args.seed), 0, 0
    varied = np.zeros(jp.V3_WIDTH, bool)
    with np.load(f'{args.served}.npz') as z:
        usual = z['mean']
    for k, i in enumerate(rng.permutation(len(parts))):
        d = positions(torch, np, args, served, parts[i], source[parts[i]])
        games.append(np.unique(d['game']))
        varied |= (np.abs(d['x'][:, :jp.V3_WIDTH] - usual) > 1e-3).any(0)
        order = rng.permutation(len(d['target']))
        for s in range(0, len(order), args.batch):
            b = order[s:s + args.batch]
            done = (k + s / len(order)) / len(parts)
            for g in opt.param_groups:
                g['lr'] = args.lr * max(min(1, (step + 1) / 100) * .5 * (1 + math.cos(math.pi * done)), .01)
            logit = net.value(net.tokens(torch.from_numpy(d['x'][b].astype(np.float32)).to(args.device)))
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit, torch.from_numpy(d['target'][b].astype(np.float32)).to(args.device),
                weight=torch.from_numpy(shares(np, d['phase'][b] == END)).to(args.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trained, 1.)
            opt.step()
            step, rows = step + 1, rows + len(b)
    torch.save({'served_sha256': origin, 'net': {k: v.cpu() for k, v in net.state_dict().items()}, 'varied': torch.from_numpy(varied),
                'games': torch.from_numpy(np.unique(np.concatenate(games)).astype(np.int64))}, args.run / 'net.pt')
    (args.run / 'log.json').write_text(json.dumps({
        'args': {k: str(v) for k, v in vars(args).items()}, 'parts': [p.name for p in parts], 'rows': rows, 'steps': step}))


SURE = 2.3263        # one-sided 99%
USUAL = 1.96         # two-sided 95%


def interval(np, d, game, z):
    """[mean, low, high], clustered by game. Never rounded: the verdict compares these numbers themselves."""
    _, at = np.unique(game, return_inverse=True)
    total, size = np.bincount(at, d), np.bincount(at)
    mean, n = total.sum() / size.sum(), len(size)
    se = np.sqrt(((total - mean * size) ** 2).sum() * n / (n - 1)) / size.sum()
    return [float(v) for v in (mean, mean - z * se, mean + z * se)]


def verdict(ends, inside):
    """Both bars on unrounded intervals: no end of a turn's loss may rise by more than ``END_BAR`` at its 99% bound, and
    the loss inside turns must fall with its whole 95% interval."""
    return all(v[2] <= END_BAR for v in ends.values()), inside[2] < 0


def shown(report):
    """``report`` with its numbers rounded, for reading only."""
    if isinstance(report, dict):
        return {k: shown(v) for k, v in report.items()}
    if isinstance(report, list):
        return [shown(v) for v in report]
    return round(report, 6) if isinstance(report, float) else report


def pinned(served):
    """The served net's npz sha256, refused unless its files are the ones pinned for the seats
    (``value_swap_seat.PINS_V3``): it is the start, the source of every target and the yardstick of the check."""
    from scripts.value_swap_seat import PINS_V3, verify
    stem = str(Path(served).resolve().relative_to(ROOT))
    if stem not in PINS_V3:
        raise ValueError(f'{served}: not a pinned value net')
    verify(stem)
    return PINS_V3[stem][1]


def export(args):
    """``checkpoints/value-NAME`` in the served format. Inputs that still never varied keep the served net's tiny spread,
    so the input guard (#657) goes on refusing them; the ones training used are open."""
    import numpy as np
    import torch
    origin, receipt = pinned(args.served), args.run / 'check.json'
    if not args.unchecked:
        report = json.loads(receipt.read_text())
        same = {'net_sha256': hashlib.sha256((args.run / 'net.pt').read_bytes()).hexdigest(), 'served_sha256': origin}
        if report['pass'] is not True or any(report[k] != v for k, v in same.items()):
            raise SystemExit(f'{receipt}: the held-out check did not pass for this net and served net')
    saved = torch.load(args.run / 'net.pt', map_location='cpu', weights_only=True)
    if saved['served_sha256'] != origin:
        raise ValueError(f'{args.run}: trained from another value net')
    state, varied = {k: v.numpy() for k, v in saved['net'].items()}, saved['varied'].numpy()
    with np.load(f'{args.served}.npz') as z:
        out = {k: z[k] for k in z.files}
    dead = (out['sd'] < 1e-3) & ~varied
    for k in [k for k in out if k.startswith('w:')]:
        out[k] = state[k[2:]].astype(out[k].dtype)
    out['sd'] = np.where(dead, out['sd'], state['sd']).astype(out['sd'].dtype)
    net = jp.make_net(torch).eval()
    net.load_state_dict(saved['net'])
    x = out['parity_x'].copy()                       # the usual parity rows, at real values where the spread is tiny
    x[:, out['sd'] < 1e-3] = out['mean'][out['sd'] < 1e-3]
    with torch.inference_mode():
        logit = net.value(net.tokens(torch.from_numpy(np.concatenate([x, np.zeros((len(x), jp.EXTRA))], 1).astype(np.float32))))
    out['parity_x'], out['parity_logit'] = x, logit.numpy().astype(out['parity_logit'].dtype)
    stem = args.out / f'value-{args.name}'
    if Path(f'{stem}.npz').exists():
        raise SystemExit(f'{stem}.npz exists; name a new artifact')
    np.savez(f'{stem}.npz', **out)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    meta = {'encoder': 'v3', 'value_arm': args.name, 'npz_sha256': sha(f'{stem}.npz'), 'pt_sha256': sha(args.run / 'net.pt'),
            'source_run': str(args.run), 'served_from': origin, 'moments': 'turn_phase',
            'shapes': {k: list(v.shape) for k, v in out.items()}}
    Path(f'{stem}.meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    print(json.dumps({k: meta[k] for k in ('value_arm', 'npz_sha256', 'pt_sha256')}
                     | {'meta_sha256': sha(f'{stem}.meta.json'), 'opened_inputs': int((varied & (state['sd'] == 1)).sum())}))


def check(args):
    """Log loss against the result on games neither net saw, new minus served, by the kind of position (95% interval)."""
    import numpy as np
    import torch
    from joint_pv_extract import file_sha256
    saved = torch.load(args.run / 'net.pt', weights_only=True)
    if saved['served_sha256'] != pinned(args.served):
        raise ValueError(f'{args.run}: trained from another value net')
    trained, source = saved['games'].numpy(), sources(args.parts, args.root)
    served = jp.make_net(torch, args.served).to(args.device).eval()
    net = jp.make_net(torch).to(args.device).eval()
    net.load_state_dict(saved['net'])
    rows = {k: [] for k in ('new', 'served', 'phase', 'game', 'lineup')}
    for part, shard in source.items():
        d = chain(np, part, shard)
        apart(np, trained, d['game'], part)
        for name, n in (('new', net), ('served', served)):
            v = values(torch, np, n, d['x'], args.device)
            rows[name].append(np.logaddexp(0, v) - d['win'] * v)
        for k in ('phase', 'game', 'lineup'):
            rows[k].append(d[k])
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    change = rows['new'] - rows['served']
    over = lambda m: interval(np, change[m], rows['game'][m], USUAL)  # noqa: E731
    out = {NAMES[k]: {'positions': int((rows['phase'] == k).sum()), 'served': float(rows['served'][rows['phase'] == k].mean()),
                      'change': over(rows['phase'] == k)} for k in np.unique(rows['phase'])}
    inside = rows['phase'] != END
    out['all inside turns'] = {'positions': int(inside.sum()), 'change': over(inside)}
    ends = {k: [] for k in ('change', 'game', 'gs3')}
    seal = json.loads((args.root / 'DONE.json').read_text())['shard_files_sha256']
    for name in args.end_shards:
        shard = args.root / f'{name}.npz'
        if not name.startswith('test-'):
            raise ValueError('end-of-turn rows are checked on test shards only')
        sealed_shard(args.root, name, seal, file_sha256)
        d = train.load_value(np, shard)
        apart(np, trained, d['game'], shard)
        with np.load(shard) as z:
            ends['gs3'].append(z['lineup'] == 1)
        n, s = (values(torch, np, m, d['x'], args.device) for m in (net, served))
        ends['change'].append(np.logaddexp(0, n) - np.logaddexp(0, s) - d['y'] * (n - s))
        ends['game'].append(d['game'])
    ends = {k: np.concatenate(v) for k, v in ends.items()}
    protected = {k: interval(np, ends['change'][m], ends['game'][m], SURE)
                 for k, m in (('all', ends['gs3'] >= 0), ('GoodSettler tables', ends['gs3']))}
    kept, better = verdict(protected, out['all inside turns']['change'])
    out['all inside turns']['pass'] = better
    out['ends of turns, every seat'] = {**protected, 'bar': END_BAR, 'pass': kept}
    out.update(net_sha256=file_sha256(args.run / 'net.pt'), served_sha256=saved['served_sha256'])
    out['pass'] = kept and better
    (args.run / 'check.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(shown(out), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    t, c, e = sub.add_parser('train'), sub.add_parser('check'), sub.add_parser('export')
    for p in (t, c):
        for name in ('parts', 'root', 'run'):
            p.add_argument(f'--{name}', type=Path, required=True)
        p.add_argument('--served', required=True)
        p.add_argument('--device', required=True)
    c.add_argument('--end-shards', nargs='+', required=True, help='test shards whose every end of turn is checked')
    for name in ('served', 'name'):
        e.add_argument(f'--{name}', required=True)
    e.add_argument('--run', type=Path, required=True)
    e.add_argument('--unchecked', action='store_true', help='smoke runs: export a net that did not pass its check')
    e.add_argument('--out', type=Path, default=ROOT / 'checkpoints')
    t.add_argument('--rows', choices=['end', 'all'], required=True)
    t.add_argument('--target', choices=['result', 'td'], required=True)
    t.add_argument('--batch', type=int, default=4096)
    t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    {'train': fit, 'check': check, 'export': export}[args.do](args)


if __name__ == '__main__':
    main()
