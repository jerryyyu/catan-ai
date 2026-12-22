"""Train a policy at scale beside an untouched served value net, plain (P) or weighted by outcome (W); and export it.

P copies the search's final moves. W is the same run, same batches in the same order, with each decision's loss scaled by
how well things went after the move played there:

* the served value net gives P(win) at each of a seat's own decisions, the game's result closes the sequence;
* the advantage is the generalized advantage estimate over those decisions (``LAMBDA`` 0.95 a decision, a horizon of
  about 20 decisions or four own turns): mostly what changed soon after the move, not the whole game's luck;
* weight = exp(advantage / its standard deviation over the training rows), clipped to ``CLIP``. A decision whose label was
  relabelled weighs 1: the outcome belongs to the move played, not to the label.

``LAMBDA``, the scale and ``CLIP`` were fixed before any W network was trained or played.

    joint_pv_policy.py weigh  --data A B --served checkpoints/value-c02v --out ADV
    joint_pv_policy.py train  --data A B VAL --val test --served checkpoints/value-c02v --arch S --run RUN [--weights ADV]
    joint_pv_policy.py export --run RUN --name NAME
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402
import joint_pv_heads as heads  # noqa: E402
import joint_pv_train as train  # noqa: E402

LAMBDA = 0.95
CLIP = (0.1, 5.0)


def advantage(np, value, win, game, seat, lam=LAMBDA):
    """GAE of each decision within its seat's run of decisions (rows of one game and seat are consecutive, in order);
    the value after the last one is the game's result. No reward before the end, no discount."""
    n = len(value)
    start = np.flatnonzero(np.r_[True, (game[1:] != game[:-1]) | (seat[1:] != seat[:-1])])
    length = np.diff(np.r_[start, n])
    after = np.r_[value[1:], 0.].astype(np.float64)
    last = start + length - 1
    after[last] = win[last]
    delta, out, at = after - value, np.zeros(n), np.zeros(len(start))
    for k in range(1, int(length.max(initial=0)) + 1):   # k-th decision from the end of every run at once
        live = length >= k
        i = last[live] - k + 1
        at[live] = delta[i] + lam * at[live]
        out[i] = at[live]
    return out


def weight(np, adv, sd, same):
    return np.where(same, np.clip(np.exp(adv / sd), *CLIP), 1.).astype(np.float32)


def side_name(path):
    return f'{path.parent.name}--{path.stem}.npz'


def weigh(args):
    """Advantages of every row of every part of ``--data``, one sidecar per part, and their pooled spread."""
    import numpy as np
    import torch
    rows = train.inventory(args.data)
    args.out.mkdir(parents=True)
    net = jp.make_net(torch, args.served).to(args.device).eval()
    total = square = count = 0.
    digests = {}
    for path in rows:
        with np.load(path) as z:
            d = {k: z[k] for k in ('x', 'win', 'game', 'seat', 'label', 'played') if k in z.files}
        value = []
        with torch.inference_mode():
            for s in range(0, len(d['x']), 4096):
                x = torch.from_numpy(d['x'][s:s + 4096].astype(np.float32)).to(args.device)
                value.append(net.value(net.tokens(x)).sigmoid().cpu().numpy())
        value = np.concatenate(value).astype(np.float64)
        adv = advantage(np, value, d['win'].astype(np.float64), d['game'], d['seat'])
        total, square, count = total + adv.sum(), square + (adv ** 2).sum(), count + len(adv)
        np.savez(args.out / side_name(path), adv=adv.astype(np.float32), value=value.astype(np.float32),
                 same=d['label'] == d['played'])
        digests[side_name(path)] = [json.loads(path.with_suffix('.json').read_text())['output_sha256'],
                                    train_sha(args.out / side_name(path))]
    mean = total / count
    out = {'served_sha256': train_sha(f'{args.served}.npz'), 'lambda': LAMBDA, 'clip': CLIP, 'rows': int(count),
           'mean': mean, 'sd': (square / count - mean ** 2) ** .5, 'parts': digests}
    (args.out / 'DONE.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != 'parts'}))


def train_sha(path):
    from joint_pv_extract import file_sha256
    return file_sha256(path)


def weighted(np, folder, served, files):
    """``load(path)`` that adds W's weights, refused unless the sidecars were made from these parts and this net."""
    seal = json.loads((folder / 'DONE.json').read_text())
    if seal['served_sha256'] != train_sha(f'{served}.npz') or seal['lambda'] != LAMBDA or tuple(seal['clip']) != CLIP:
        raise ValueError(f'{folder}: advantages of another value net or setting')
    for path in files:
        part = json.loads(path.with_suffix('.json').read_text())['output_sha256']
        if seal['parts'].get(side_name(path)) != [part, train_sha(folder / side_name(path))]:
            raise ValueError(f'{folder}: no matching advantages for {path}')

    def load(path):
        out = train.load_part(np, path)
        with np.load(folder / side_name(path)) as z:
            out['weight'] = weight(np, z['adv'], seal['sd'], z['same'])
        return out
    return load, {k: v for k, v in seal.items() if k != 'parts'}


def run(args):
    import numpy as np
    import torch
    rows = train.inventory(args.data)
    val = [p for p in rows if p.name.startswith(args.val)]
    files = [p for p in rows if p not in val]
    load, weights = weighted(np, args.weights, args.served, files) if args.weights else (None, None)
    args.run.mkdir(parents=True)

    def save(net, step):
        tmp = args.run / 'latest.tmp'
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'step': step}, tmp)
        tmp.rename(args.run / 'latest.pt')
    net, info = heads.fit(torch, np, args.arch, args.served, files, [rows[p] for p in files], args, load, save)
    held = heads.score(torch, np, net, val, args.device)
    torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}}, args.run / 'net.pt')
    log = {'args': {k: str(v) for k, v in vars(args).items() if k != 'do'}, 'arch': args.arch, 'served': args.served,
           'served_sha256': train_sha(f'{args.served}.npz'), 'weights': weights,
           'decisions_per_epoch': sum(rows[p] for p in files), **info, 'held_out': heads.summary(np, held),
           'data_sha256': hashlib.sha256(json.dumps(sorted(json.loads(p.with_suffix('.json').read_text())['output_sha256']
                                                           for p in files)).encode()).hexdigest()}
    (args.run / 'log.json').write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1), flush=True)


def export(folder, name, out=ROOT / 'checkpoints'):
    """``checkpoints/joint-NAME`` (npz local, metadata committed) for the arena seats."""
    import numpy as np
    import torch
    log = json.loads((folder / 'log.json').read_text())
    state = torch.load(folder / 'net.pt', map_location='cpu', weights_only=True)['state']
    stem = Path(out) / f'joint-{name}'
    if Path(f'{stem}.npz').exists():
        raise SystemExit(f'{stem}.npz exists; name a new artifact')
    np.savez(f'{stem}.npz', **{k: v.numpy() for k, v in state.items()})
    meta = {'kind': jp.KIND, 'npz_sha256': train_sha(f'{stem}.npz'), 'pt_sha256': train_sha(folder / 'net.pt'),
            'actions': jp.N_ACTIONS, 'arch': log['arch'], 'served': log['served'],
            'served_sha256': log['served_sha256'], 'training': log}
    Path(f'{stem}.meta.json').write_text(json.dumps(meta, indent=1, sort_keys=True) + '\n')
    return stem


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    w, t, e = (sub.add_parser(k) for k in ('weigh', 'train', 'export'))
    for p in (w, t):
        p.add_argument('--data', type=Path, nargs='+', required=True)
        p.add_argument('--served', required=True)
        p.add_argument('--device', default='mps')
    w.add_argument('--out', type=Path, required=True)
    t.add_argument('--val', required=True)
    t.add_argument('--arch', choices=heads.ARMS, required=True)
    t.add_argument('--run', type=Path, required=True)
    t.add_argument('--weights', type=Path)
    for name, default in (('epochs', 2), ('batch', 1024), ('group', 6), ('seed', 28000)):
        t.add_argument(f'--{name}', type=int, default=default)
    t.add_argument('--lr-head', type=float, default=1e-3)
    t.add_argument('--lr-trunk', type=float, default=2e-4)
    e.add_argument('--run', type=Path, required=True)
    e.add_argument('--name', required=True)
    args = ap.parse_args(argv)
    if args.do == 'export':
        print(export(args.run, args.name))
        return SimpleNamespace()
    return weigh(args) if args.do == 'weigh' else run(args)


if __name__ == '__main__':
    main()
