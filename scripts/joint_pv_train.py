"""Train the joint policy + value network (``joint_pv``) on search moves and game results.

* policy: cross-entropy on the search's final move over the legal actions (``joint_pv_extract`` rows);
* value: P(win) from game results, on end-of-turn rows of the producer's value shards (``--value-root``: v2 rows +
  context, any number of games), the positions the search scores its plans with, each row about once; and on a fixed
  ``--decision-value`` share of the decisions. One result repeats over about 100 decisions of a seat, and training
  on all of them for several epochs memorizes games (held-out end-of-turn log loss 0.482 -> 0.608 after one epoch).
  The end-of-turn target blends the result with the starting net's P(win) (``--teacher``).

Both losses update one trunk (initialized from the c01vm value export). The trunk and value head use ``--lr-trunk``,
the new heads ``--lr-head``; one cosine schedule. Validation parts are named explicitly and never trained on.

    python scripts/joint_pv_train.py --data OUT --val test-0000 --value-root ROOT --run runs/jpv-1 --epochs 3
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import queue
import random
import sys
import threading
import time
import zlib

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402

GROUP = 3        # decision parts shuffled together


def load_part(np, path, decision_value=0.0):
    with np.load(path) as z:
        out = {k: z[k] for k in ('x', 'legal', 'label', 'win', 'phase')}
    # the same few decisions carry a value target in every epoch
    pick = np.random.default_rng(zlib.crc32(path.name.encode()))
    out['valued'] = pick.random(len(out['label'])) < decision_value
    return out


def load_value(np, root, shard):
    """[n, 1797 + EXTRA] end-of-turn rows and their outcomes of one producer shard."""
    from scripts.vpto_perf_v3_columns import extend_columns
    with np.load(root / f'{shard}.npz') as z:
        x, ctx, y = z['x'], z['ctx'], z['y']
    v3 = extend_columns(x, ctx, build_dir=ROOT / 'runs/v3-end-turn-batch')
    return np.concatenate([v3, np.zeros((len(v3), jp.EXTRA), np.float16)], 1), y


def value_per_epoch(files, batch, value_share):
    """Value shards an epoch reads (about 68,000 rows each)."""
    rows = sum(json.loads(p.with_suffix('.json').read_text())['rows'] for p in files)
    return math.ceil(rows * value_share / (1 - value_share) / 68_000)


def stream(np, files, value_files, root, batch, value_share, decision_value, seed, epoch, out, stop):
    """Producer thread: shuffled (x, legal, label, y, has_policy) batches; value rows fill ``value_share``."""
    rng = np.random.default_rng(seed + epoch)
    order = [files[i] for i in rng.permutation(len(files))]
    fixed = np.random.default_rng(seed).permutation(len(value_files))   # epochs continue one pass over the shards
    vorder = [value_files[i] for i in np.roll(fixed, -epoch * value_per_epoch(files, batch, value_share))]
    n_value = int(batch * value_share)
    n_policy = batch - n_value
    vx = vy = None
    vpos = 0
    for lo in range(0, len(order), GROUP):
        parts = [load_part(np, p, decision_value) for p in order[lo:lo + GROUP]]
        data = {k: np.concatenate([p[k] for p in parts]) for k in ('x', 'legal', 'label', 'win', 'valued')}
        del parts
        idx = rng.permutation(len(data['label']))
        for s in range(0, len(idx) - n_policy + 1, n_policy):
            if stop.is_set():
                return
            i = np.sort(idx[s:s + n_policy])
            x, y, valued = data['x'][i], data['win'][i], data['valued'][i]
            legal, label = data['legal'][i], data['label'][i].astype(np.int64)
            if n_value:
                if vx is None or vpos + n_value > len(vy):
                    vx, vy = load_value(np, root, vorder[0])
                    vorder = vorder[1:] + vorder[:1]
                    p = rng.permutation(len(vy))
                    vx, vy, vpos = vx[p], vy[p], 0
                x = np.concatenate([x, vx[vpos:vpos + n_value]])
                y = np.concatenate([y, vy[vpos:vpos + n_value]])
                vpos += n_value
            out.put((x, legal, label, y, valued))
    out.put(None)


def produce(*args):
    """``stream`` in the loader thread; a failure reaches the training loop instead of leaving it waiting."""
    out = args[-2]
    try:
        stream(*args)
    except BaseException as exc:  # noqa: BLE001 (re-raised by the consumer)
        out.put(exc)


def batches(q):
    while (item := q.get()) is not None:
        if isinstance(item, BaseException):
            raise RuntimeError('the training loader failed') from item
        yield item


def unpack(torch, np, legal, device):
    return torch.from_numpy(np.unpackbits(legal, 1)[:, :jp.N_ACTIONS].astype(bool)).to(device)


def evaluate(torch, np, net, files, value, device, batch=2048):
    """Held-out policy cross-entropy and top-1 agreement by phase; value log loss on decisions and end-of-turn rows."""
    net.eval()
    hit, ce, phases, v_loss, wins = [], [], [], [], []
    with torch.inference_mode():
        for path in files:
            d = load_part(np, path)
            for s in range(0, len(d['label']), batch):
                sl = slice(s, s + batch)
                p, v = net(torch.from_numpy(d['x'][sl].astype(np.float32)).to(device))
                p = p.masked_fill(~unpack(torch, np, d['legal'][sl], device), -1e9).log_softmax(-1).cpu().numpy()
                lab = d['label'][sl]
                hit.append(p.argmax(1) == lab)
                ce.append(-p[np.arange(len(lab)), lab])
                phases.append(d['phase'][sl])
                y = torch.from_numpy(d['win'][sl].astype(np.float32)).to(device)
                v_loss.append(torch.nn.functional.binary_cross_entropy_with_logits(v, y, reduction='none').cpu().numpy())
        for s in range(0, len(value[1]), batch):
            v = net.value(net.tokens(torch.from_numpy(value[0][s:s + batch].astype(np.float32)).to(device)))
            y = torch.from_numpy(value[1][s:s + batch].astype(np.float32)).to(device)
            wins.append(torch.nn.functional.binary_cross_entropy_with_logits(v, y, reduction='none').cpu().numpy())
    hit, ce, phases = (np.concatenate(a) for a in (hit, ce, phases))
    net.train()
    return {'top1': float(hit.mean()), 'ce': float(ce.mean()), 'value_ll_decisions': float(np.concatenate(v_loss).mean()),
            'value_ll_end_turn': float(np.concatenate(wins).mean()),
            'by_phase': {jp.PHASES[k]: [int((phases == k).sum()), round(float(hit[phases == k].mean()), 4),
                                        round(float(ce[phases == k].mean()), 4)] for k in np.unique(phases)}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, nargs='+', required=True)
    ap.add_argument('--val', nargs='+', required=True, help='part name prefixes held out')
    ap.add_argument('--value-root', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--init', default='checkpoints/value-c01vm', help='value export, or a joint checkpoint (.pt)')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--value-share', type=float, default=0.25)
    ap.add_argument('--decision-value', type=float, default=0.02)
    ap.add_argument('--teacher', type=float, default=0.5, help="weight of the starting net's P(win) in the target")
    ap.add_argument('--value-weight', type=float, default=1.0)
    ap.add_argument('--lr-trunk', type=float, default=2e-4)
    ap.add_argument('--lr-head', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=28000)
    ap.add_argument('--device', default='mps')
    args = ap.parse_args(argv)
    import numpy as np
    import torch
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.run.mkdir(parents=True)
    files = sorted(p for d in args.data for p in d.glob('*.npz') if '.tmp' not in p.name)
    val = [p for p in files if p.name.startswith(tuple(args.val))]
    files = [p for p in files if p not in val]
    counts = [json.loads(p.with_suffix('.json').read_text())['rows'] for p in files]
    value_files = sorted(p.stem for p in args.value_root.glob('train-*.npz'))
    vx, vy = load_value(np, args.value_root, 'test-0001')
    value_val = vx[::3], vy[::3]
    joint = args.init.endswith('.pt')
    net = jp.make_net(torch, None if joint else args.init)
    if joint:
        net.load_state_dict(torch.load(args.init, map_location='cpu', weights_only=True)['state'])
    net.to(args.device)
    start = copy.deepcopy(net).eval()
    new = [p for n, p in net.named_parameters() if n.startswith(('p_', 'extra'))]
    old = [p for n, p in net.named_parameters() if not n.startswith(('p_', 'extra'))]
    opt = torch.optim.AdamW([{'params': old, 'lr': args.lr_trunk}, {'params': new, 'lr': args.lr_head}],
                            weight_decay=0.01)
    base = [g['lr'] for g in opt.param_groups]
    total = int(args.epochs * sum(counts) / (args.batch * (1 - args.value_share)))
    log = {'args': {k: str(v) for k, v in vars(args).items()}, 'train_rows': sum(counts), 'parts': len(files),
           'part_files': [str(p.resolve()) for p in files + val],
           'val': [p.name for p in val], 'start': evaluate(torch, np, net, val, value_val, args.device), 'epochs': []}
    print(json.dumps(log['start']), flush=True)
    step, t0 = 0, time.time()
    bce, xent = torch.nn.functional.binary_cross_entropy_with_logits, torch.nn.functional.cross_entropy
    for epoch in range(args.epochs):
        q, stop = queue.Queue(8), threading.Event()
        threading.Thread(target=produce, daemon=True, args=(np, files, value_files, args.value_root, args.batch,
                                                           args.value_share, args.decision_value, args.seed, epoch,
                                                           q, stop)).start()
        run_p = run_v = seen = 0.
        for x, legal, label, y, valued in batches(q):
            n = len(label)
            scale = min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
            for g, b in zip(opt.param_groups, base):
                g['lr'] = b * max(scale, 0.01)
            xb = torch.from_numpy(x.astype(np.float32)).to(args.device)
            h = net.tokens(xb)
            p = net.policy(h[:n]).masked_fill(~unpack(torch, np, legal, args.device), -1e9)
            lp = xent(p, torch.from_numpy(label).to(args.device))
            target = torch.from_numpy(y.astype(np.float32)).to(args.device)
            with torch.no_grad():
                known = start.value(start.tokens(xb[n:])).sigmoid()
            v = net.value(h)
            lv = bce(v[n:], (1 - args.teacher) * target[n:] + args.teacher * known)
            on = torch.from_numpy(valued.astype(np.float32)).to(args.device)
            lv = lv + args.value_share * (bce(v[:n], target[:n], reduction='none') * on).sum() / on.sum().clamp_min(1)
            opt.zero_grad()
            (lp + args.value_weight * lv).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                run_p, run_v, seen = run_p + lp.item(), run_v + lv.item(), seen + 1
            if step % 500 == 0:
                print(f'{epoch} {step}/{total} ce {run_p / seen:.4f} v {run_v / seen:.4f} '
                      f'{step * args.batch / (time.time() - t0):.0f} rows/s', flush=True)
                run_p = run_v = seen = 0.
        row = {'epoch': epoch, 'step': step, 'seconds': round(time.time() - t0),
               **evaluate(torch, np, net, val, value_val, args.device)}
        log['epochs'].append(row)
        print(json.dumps(row), flush=True)
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'epoch': epoch}, args.run / 'net.pt')
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'epoch': epoch},
                   args.run / f'epoch-{epoch}.pt')
        (args.run / 'log.json').write_text(json.dumps(log, indent=1))


if __name__ == '__main__':
    main()
