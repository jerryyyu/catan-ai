"""What does freezing the value net cost the policy? Three arms on the same decisions, split and training budget.

    H1  a policy head on the frozen served value net (``joint_pv.make_head``, no new transformer layer)
    H2  the same with two new transformer layers
    S   a separate policy network: a copy of the served trunk, fully trainable, beside the untouched value net

Every arm trains on the search's final moves only (no value loss) with the same batches in the same order, epochs,
batch size, head learning rate and schedule; S's trunk uses loop 1's trunk rate. Reports held-out agreement and log loss
overall and by phase, per-game-clustered differences to S, whether the served value is bit-identical, and the latency
of one shared pass against two on one CPU thread.

    python scripts/joint_pv_heads.py --data DIR --val test-0000 --served checkpoints/value-c02v --run RUN
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import queue
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import joint_pv as jp  # noqa: E402
import joint_pv_train as train  # noqa: E402

ARMS = ('H1', 'H2', 'S')


def make_arm(torch, arm, served):
    return jp.make_net(torch, served) if arm == 'S' else jp.make_head(torch, served, *jp.HEAD_SHAPES[arm])


def value_state(net):
    """The served value half inside an arm's net."""
    return {k: v.detach().cpu().clone() for k, v in getattr(net, 'trunk', net).state_dict().items()
            if not k.startswith('p_')}


def fit(torch, np, arm, served, files, counts, args, load=None, save=None, start=None):
    """Train one arm, from ``start`` (a state) if given; ``load`` reads a part (default ``load_part``), ``save(net, step)`` is called ten times a run."""
    load = load or (lambda path: train.load_part(np, path))
    torch.manual_seed(args.seed)
    net = make_arm(torch, arm, served)
    if start is not None:
        net.load_state_dict(start)
    net = net.to(args.device).train()
    before = value_state(net)
    fast = [p for n, p in net.named_parameters() if p.requires_grad and (arm != 'S' or n.startswith(('p_', 'extra')))]
    slow = [p for n, p in net.named_parameters() if arm == 'S' and p.requires_grad and not n.startswith(('p_', 'extra'))
            and not n.startswith('head')]
    groups = [{'params': fast, 'lr': args.lr_head}] + ([{'params': slow, 'lr': args.lr_trunk}] if slow else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    base = [g['lr'] for g in opt.param_groups]
    plans = [train.plan(np, counts, args.group, args.batch, args.seed + e) for e in range(args.epochs)]
    total, step, t0, last = sum(len(s) for _, s in plans), 0, time.time(), []
    for epoch, (order, sizes) in enumerate(plans):
        used, q, stop = train.Ledger(np, files, counts), queue.Queue(8), threading.Event()
        threading.Thread(target=train.produce, daemon=True, args=(np, files, order, sizes, used.start, [], {}, 0, load,
                                                                  args.group, args.seed + epoch, q, stop)).start()
        for d, _ in train.batches(q):
            used.mark(d['at'])
            scale = min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
            for g, b in zip(opt.param_groups, base):
                g['lr'] = b * max(scale, 0.01)
            p, _ = net(torch.from_numpy(d['x'].astype(np.float32)).to(args.device))
            p = p.masked_fill(~train.unpack(torch, np, d['legal'], args.device), -1e9)
            loss = train.policy_loss(torch, p, torch.from_numpy(d['label'].astype(np.int64)).to(args.device),
                                     torch.from_numpy(d['weight']).to(args.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad], 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                last = (last + [loss.item()])[-20:]
            if save and step % max(total // 10, 1) == 0:
                save(net, step)
            if step % 2000 == 0:
                print(f'{arm} {epoch} {step}/{total} ce {sum(last) / len(last):.4f} {time.time() - t0:.0f} s', flush=True)
        used.check('decisions of')
    after = value_state(net)
    frozen = all(torch.equal(before[k], after[k]) for k in before)
    return net, {'steps': step, 'seconds': round(time.time() - t0), 'train_ce_last': sum(last) / max(len(last), 1),
                 'trained_params': sum(p.numel() for p in net.parameters() if p.requires_grad), 'value_tensors_equal': frozen}


def score(torch, np, net, files, device, batch=2048):
    """Per held-out decision: hit, log loss, phase and game."""
    out = {k: [] for k in ('hit', 'ce', 'phase', 'game')}
    net.eval()
    with torch.inference_mode():
        for path in files:
            d = train.load_part(np, path)
            with np.load(path) as z:
                out['game'].append(z['game'])
            out['phase'].append(d['phase'])
            for s in range(0, len(d['label']), batch):
                p, _ = net(torch.from_numpy(d['x'][s:s + batch].astype(np.float32)).to(device))
                p = p.masked_fill(~train.unpack(torch, np, d['legal'][s:s + batch], device), -1e9)
                p = p.log_softmax(-1).cpu().numpy()
                lab = d['label'][s:s + batch]
                out['hit'].append(p.argmax(1) == lab)
                out['ce'].append(-p[np.arange(len(lab)), lab])
    return {k: np.concatenate(v) for k, v in out.items()}


def summary(np, r):
    return {'top1': float(r['hit'].mean()), 'ce': float(r['ce'].mean()), 'by_phase': {
        jp.PHASES[k]: {'n': int((r['phase'] == k).sum()), 'top1': float(r['hit'][r['phase'] == k].mean()),
                       'ce': float(r['ce'][r['phase'] == k].mean())} for k in np.unique(r['phase'])}}


def gap(np, a, b, key, phase=None):
    """Mean difference a - b with a 95% interval clustered by game."""
    m = np.ones(len(a[key]), bool) if phase is None else a['phase'] == phase
    _, at = np.unique(a['game'][m], return_inverse=True)
    d = (a[key].astype(np.float64) - b[key].astype(np.float64))[m]
    total, size = np.bincount(at, d), np.bincount(at)
    mean, n = total.sum() / size.sum(), len(size)
    se = np.sqrt(((total - mean * size) ** 2).sum() * n / (n - 1)) / size.sum()
    return [float(v) for v in (mean, mean - 1.96 * se, mean + 1.96 * se)]   # unrounded: some callers decide on these


def latency(torch, np, nets, served, row, reps=400):
    """Milliseconds for one root decision on one CPU thread: policy and value from one pass, or from two nets."""
    torch.set_num_threads(1)
    x, value = torch.from_numpy(row[None].astype(np.float32)), jp.make_net(torch, served).eval()
    out = {}
    with torch.inference_mode():
        for arm, net in nets.items():
            net = net.to('cpu').eval()
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                net(x)
                if arm == 'S':
                    value.value(value.tokens(x))
                times.append(1000 * (time.perf_counter() - t0))
            out[arm] = {'p50': round(float(np.median(times)), 3), 'p95': round(float(np.quantile(times, .95)), 3)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--served', required=True)
    ap.add_argument('--reference', help='loop 1 artifact stem scored on the same decisions')
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--arms', nargs='+', default=list(ARMS), choices=ARMS)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--batch', type=int, default=768)
    ap.add_argument('--group', type=int, default=3)
    ap.add_argument('--lr-head', type=float, default=1e-3)
    ap.add_argument('--lr-trunk', type=float, default=2e-4)
    ap.add_argument('--seed', type=int, default=28000)
    ap.add_argument('--device', default='mps')
    args = ap.parse_args(argv)
    import numpy as np
    import torch
    args.run.mkdir(parents=True, exist_ok=True)
    every = sorted(p for p in args.data.glob('*.npz') if '.tmp' not in p.name)
    val = [p for p in every if p.name.startswith(args.val)]
    files = [p for p in every if p not in val]
    counts = [json.loads(p.with_suffix('.json').read_text())['rows'] for p in files]
    out = {'args': {k: str(v) for k, v in vars(args).items()}, 'train_rows': sum(counts), 'arms': {}, 'minus_S': {}}
    rows, nets = {}, {}
    for arm in args.arms:
        path = args.run / f'{arm}.pt'
        if path.exists():
            raise SystemExit(f'{path} exists; use a fresh run folder')
        net, info = fit(torch, np, arm, args.served, files, counts, args)
        torch.save({'state': net.state_dict(), 'arm': arm, 'served': args.served}, path)
        rows[arm], nets[arm] = score(torch, np, net, val, args.device), net
        out['arms'][arm] = {**info, **summary(np, rows[arm])}
        print(json.dumps({arm: out['arms'][arm]}), flush=True)
        (args.run / 'report.json').write_text(json.dumps(out, indent=1))
    x = train.load_part(np, val[0])['x']
    probe = torch.from_numpy(x[:4096].astype(np.float32))
    served = jp.make_net(torch, args.served).eval()
    with torch.inference_mode():
        want = served.value(served.tokens(probe))
        for arm in args.arms:
            net = nets[arm].to('cpu').eval()
            out['arms'][arm]['value_outputs_bit_identical'] = bool(torch.equal(net(probe)[1], want))
    if args.reference:
        rows['loop1'] = score(torch, np, jp.load(args.reference).to(args.device), val, args.device)
        out['arms']['loop1'] = summary(np, rows['loop1'])
    for arm in rows:
        if arm != 'S' and 'S' in rows:
            out['minus_S'][arm] = {'top1': gap(np, rows[arm], rows['S'], 'hit'), 'ce': gap(np, rows[arm], rows['S'], 'ce'),
                                   'ce_by_phase': {jp.PHASES[k]: gap(np, rows[arm], rows['S'], 'ce', k)
                                                   for k in np.unique(rows['S']['phase'])}}
    out['latency_ms'] = latency(torch, np, nets, args.served, x[1000])
    (args.run / 'report.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('minus_S', 'latency_ms')}, indent=1))


if __name__ == '__main__':
    main()
