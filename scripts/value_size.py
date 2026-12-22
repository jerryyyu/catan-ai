"""Offline size comparison for the value net: several sizes trained from scratch in lockstep on the same rows.

Every net in a run sees the same batches (rows, order, symmetry draw) under c02v's recipe (win BCE + 0.5 x margin
Huber / 5 + 0.25 x rank CE, AdamW, weight decay .05, dropout .1, batch 4096, 3% warmup then cosine to 0, one of 12
symmetries per row). Rows are the R19 / R20 on-policy shards in one fixed random order (``order.json``); a run of N rows
reads the first N, so smaller budgets are prefixes of larger ones. Each budget is its own run with its own cosine, so
its end point is comparable. Research only: nothing here is served.

    value_size.py train --dir WORK --name a4 --rows 4000000 --nets S:0.0014 M:0.0014 L:0.0007
    value_size.py score --dir WORK --name a4
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'scripts', ROOT / 'src', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SIZES = {'S': {}, 'M': {'d': 192, 'heads': 6, 'mlp': 384, 'layers': 5}, 'L': {'d': 256, 'heads': 8, 'mlp': 512, 'layers': 6}}
BATCH, MICRO, GROUP, DROP = 4096, 512, 4, .1
ROOTS = {'r19u': 'value-data-r19-500k-ultra', 'r19m': 'value-data-r19-500k-mini', 'r20u': 'value-data-r20-500k-ultra',
         'r20m': 'value-data-r20-500k-mini'}
FREE_GB = 3.0


def shard_path(work, root, stem):
    local = Path(work) / 'data' / ROOTS[root] / f'{stem}.npz'
    return local if local.exists() else Path.home() / 'catan-rank' / 'runs' / ROOTS[root] / f'{stem}.npz'


def int_columns():
    """v3 columns that are 0/1 flags in every row (board one-hots, pieces, roads, ports, open and buildable flags)."""
    import encoding_v3 as e
    m = np.zeros(e.WIDTH, bool)
    m[:1196] = True
    m[6:152:8] = False                       # pips / 5
    v = e.XV0 + np.arange(54) * e.VX
    m[v] = m[v + 1] = True
    m[e.XE0:e.XP0] = True
    return m


def load_shard(path):
    from v3_columns import extend_columns
    with np.load(path) as z:
        x = extend_columns(z['x'], z['ctx'])
        fv = z['final_vp'].astype(np.float32)
        ic = int_columns()
        u = x[:, ic]
        if not ((u == 0) | (u == 1)).all():
            raise ValueError(f'{path}: a flag column holds another value')
        return (u.astype(np.uint8), x[:, ~ic], z['y'].astype(np.float32), fv[:, 0] - fv[:, 1:].max(1),
                z['rank'].astype(np.int64) - 1, z['game'], z['turn'], z['lineup'], z['bot'])


def make_net(torch, size, drop=DROP):
    """``tiles_v3``'s net plus c02v's margin and rank heads. The last layer is computed for the global token only, the
    one token the heads read, so outputs and gradients equal the full net's."""
    import tiles_v3
    F, nn = torch.nn.functional, torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = tiles_v3.make_net_v3(torch, SIZES[size])
            d = self.net.pos.shape[1]
            self.margin, self.rank = nn.Linear(d, 1), nn.Linear(d, 4)
            self.nh = SIZES[size].get('heads', 4)

        def forward(self, x):
            n, p = self.net, drop if self.training else 0.
            h = torch.cat([n.tile(x[:, n.tidx]), n.player(x[:, n.pidx]), n.glob(x[:, n.gidx]).unsqueeze(1)], 1)
            h = h + n.pos + n.kind[n.types]
            layers = n.encoder.layers
            for i, l in enumerate(layers):
                last = i == len(layers) - 1
                m = l.norm1(h)
                b, d = len(x), m.shape[-1]
                w, bias = l.self_attn.in_proj_weight, l.self_attn.in_proj_bias
                q = F.linear(m[:, -1:] if last else m, w[:d], bias[:d])
                k, v = F.linear(m, w[d:], bias[d:]).chunk(2, -1)
                split = lambda a: a.view(b, -1, self.nh, d // self.nh).transpose(1, 2)  # noqa: E731
                o = F.scaled_dot_product_attention(split(q), split(k), split(v), dropout_p=p)
                h = (h[:, -1:] if last else h) + F.dropout(l.self_attn.out_proj(o.transpose(1, 2).reshape(b, -1, d)), p)
                f = F.dropout(F.relu(l.linear1(l.norm2(h))), p)
                h = h + F.dropout(l.linear2(f), p)
            r = n.norm(h[:, -1])
            return n.head(r)[:, 0], self.margin(r)[:, 0], self.rank(r)
    return Net()


def free_gb():
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout.splitlines()
    page = int(out[0].split('page size of ')[1].split()[0])
    want = ('Pages free', 'Pages inactive', 'Pages speculative')
    return sum(int(x.split(':')[1].strip(' .')) for x in out if x.startswith(want)) * page / 1e9


def guard(torch, dev):
    """Wait while the host has less than FREE_GB of free + inactive memory (shengji and others come first), after
    returning this process's cached GPU memory."""
    waited = 0
    if dev.type == 'mps' and free_gb() < FREE_GB + .5:
        torch.mps.empty_cache()
    while free_gb() < FREE_GB:
        if waited % 300 == 0:
            print(json.dumps({'paused_low_memory_gb': round(free_gb(), 2)}), flush=True)
        time.sleep(10)
        waited += 10
    return waited


class Feed:
    """Groups of GROUP shards read by worker processes, one group ahead."""

    def __init__(self, work, shards, workers):
        import multiprocessing as mp
        self.pool = mp.get_context('spawn').Pool(workers)
        self.paths = [str(shard_path(work, *s)) for s in shards]

    def __iter__(self):
        groups = [self.paths[i:i + GROUP] for i in range(0, len(self.paths), GROUP)]
        pending = self.pool.map_async(load_shard, groups[0], chunksize=1)
        for i in range(len(groups)):
            parts = pending.get()
            pending = self.pool.map_async(load_shard, groups[i + 1], chunksize=1) if i + 1 < len(groups) else None
            group = [np.concatenate([p[k] for p in parts]) for k in range(5)]
            del parts
            yield group


def batch_x(np_u, np_f, rows, cols, torch, dev, mean, sd):
    ic, fc = cols
    x = torch.empty((len(rows), len(ic) + len(fc)), device=dev)
    x[:, ic] = torch.from_numpy(np_u[rows]).to(dev).float()
    x[:, fc] = torch.from_numpy(np_f[rows]).to(dev).float()
    return (x - mean) / sd


def setup(args):
    import torch
    import tiles_v3
    z = np.load(args.standardization)
    dev = torch.device(args.device)
    m = int_columns()
    cols = tuple(torch.from_numpy(np.flatnonzero(c)).to(dev) for c in (m, ~m))
    return torch, dev, torch.from_numpy(z['mean']).to(dev), torch.from_numpy(z['sd']).to(dev), cols, \
        tiles_v3.symmetry_index_v3(torch).to(dev)


def train(args):
    torch, dev, mean, sd, cols, perms = setup(args)
    F = torch.nn.functional
    order = json.loads((Path(args.dir) / 'order.json').read_text())
    out = Path(args.dir) / 'runs' / args.name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'DONE.json').exists():
        raise SystemExit(f'{out} is complete')
    nets, spec = {}, {}
    for s in args.nets:
        size, lr = s.split(':')
        torch.manual_seed(args.seed)
        nets[s] = make_net(torch, size).to(dev)
        spec[s] = float(lr)
    steps = args.rows // BATCH
    warm = max(1, int(.03 * steps))
    lam = lambda t: (t + 1) / warm if t < warm else .5 * (1 + math.cos(math.pi * min(1., (t - warm) / max(1, steps - warm))))  # noqa: E731
    opts = {s: torch.optim.AdamW(n.parameters(), lr=spec[s], weight_decay=.05, fused=True) for s, n in nets.items()}
    val = [np.concatenate(c) for c in zip(*[load_shard(shard_path(args.dir, *v))[:5] for v in order['val']])]
    vi = np.sort(np.random.default_rng(0).choice(len(val[2]), 60_000, replace=False))

    def validate():
        rec = {}
        for s, n in nets.items():
            n.eval()
            with torch.no_grad():
                t = 0.
                for a in range(0, len(vi), 2000):
                    r = vi[a:a + 2000]
                    t += float(F.binary_cross_entropy_with_logits(
                        n(batch_x(val[0], val[1], r, cols, torch, dev, mean, sd))[0],
                        torch.from_numpy(val[2][r]).to(dev), reduction='sum'))
            n.train()
            rec[s] = t / len(vi)
        return rec
    gen = torch.Generator().manual_seed(args.seed)
    state = out / 'state.pt'
    done_groups = step = 0
    history, spent = [], 0.
    if state.exists():
        ck = torch.load(state, map_location='cpu', weights_only=False)
        for s in nets:
            nets[s].load_state_dict(ck['nets'][s])
            opts[s].load_state_dict(ck['opts'][s])
        gen.set_state(ck['gen'])
        done_groups, step, history, spent = ck['groups'], ck['step'], ck['history'], ck['seconds']
    feed = Feed(args.dir, order['train'][done_groups * GROUP:args.max_shards], args.workers)
    t0, at, sums = time.time(), step, {s: 0. for s in nets}
    waited, marks = 0, args.marks
    next_mark = (step // marks + 1) * marks
    for g in feed:
        for idx in torch.randperm(len(g[2]), generator=gen).split(BATCH):
            if len(idx) < BATCH or step >= steps:
                break
            if step % 20 == 0:
                waited += guard(torch, dev)
            rows = np.sort(idx.numpy())
            x = batch_x(g[0], g[1], rows, cols, torch, dev, mean, sd)
            x = torch.gather(x, 1, perms[torch.randint(0, 12, (BATCH,), generator=gen).to(dev)])
            y, mg, rk = (torch.from_numpy(c[rows]).to(dev) for c in g[2:5])
            for s, n in nets.items():
                for q in opts[s].param_groups:
                    q['lr'] = spec[s] * lam(step)
                opts[s].zero_grad()
                for a in range(0, BATCH, MICRO):
                    c = slice(a, a + MICRO)
                    w, m, r = n(x[c])
                    loss = F.binary_cross_entropy_with_logits(w, y[c]) + .5 * F.huber_loss(m, mg[c] / 5) \
                        + .25 * F.cross_entropy(r, rk[c])
                    (loss * MICRO / BATCH).backward()
                opts[s].step()
            step += 1
            if step == next_mark or step == steps:
                rec = {'step': step, 'rows': step * BATCH, 'val': validate(), 'seconds': round(spent + time.time() - t0),
                       'rows_per_s': round((step - at) * BATCH / (time.time() - t0 - waited)), 'waited_s': waited,
                       'free_gb': round(free_gb(), 2), 'mps_gb': round(torch.mps.driver_allocated_memory() / 1e9, 2)
                       if dev.type == 'mps' else None}
                history.append(rec)
                print(json.dumps(rec), flush=True)
                next_mark += marks
        done_groups += 1
        if step >= steps:
            break
        if done_groups % 8 == 0:
            tmp = out / 'state.tmp'
            torch.save({'nets': {s: n.state_dict() for s, n in nets.items()}, 'opts': {s: o.state_dict() for s, o in
                        opts.items()}, 'gen': gen.get_state(), 'groups': done_groups, 'step': step, 'history': history,
                        'seconds': spent + time.time() - t0}, tmp)
            os.replace(tmp, state)
    feed.pool.terminate()
    if step < steps:
        raise SystemExit(f'ran out of rows at step {step} of {steps}')
    for s, n in nets.items():
        torch.save({'size': s.split(':')[0], 'lr': spec[s], 'state': {k: v.cpu() for k, v in n.state_dict().items()}},
                   out / f'{s.replace(":", "_")}.pt')
    state.unlink(missing_ok=True)
    (out / 'DONE.json').write_text(json.dumps({'rows': steps * BATCH, 'nets': args.nets, 'seed': args.seed,
        'history': history, 'params': {s: sum(p.numel() for p in n.net.parameters()) for s, n in nets.items()}}, indent=1))


def score(args):
    """Win logits of every net of a run on every held-out test row (``scores.npz``); labels once in ``test.npz``."""
    torch, dev, mean, sd, cols, _ = setup(args)
    order = json.loads((Path(args.dir) / 'order.json').read_text())
    out = Path(args.dir) / 'runs' / args.name
    nets = {}
    for p in sorted(out.glob('*.pt')):
        if p.stem != 'state':
            ck = torch.load(p, map_location='cpu', weights_only=False)
            nets[p.stem] = make_net(torch, ck['size']).to(dev).eval()
            nets[p.stem].load_state_dict(ck['state'])
    got, lab = {s: [] for s in nets}, []
    for r in order['test']:
        d = load_shard(shard_path(args.dir, *r))
        lab.append([d[2], *d[5:9]])
        with torch.no_grad():
            for a in range(0, len(d[2]), 2000):
                x = batch_x(d[0], d[1], np.arange(a, min(a + 2000, len(d[2]))), cols, torch, dev, mean, sd)
                for s, n in nets.items():
                    got[s].append(n(x)[0].float().cpu().numpy())
    np.savez(out / 'scores.npz', **{s: np.concatenate(v) for s, v in got.items()})
    test = Path(args.dir) / 'test.npz'
    if not test.exists():
        np.savez(test, **{k: np.concatenate([x[i] for x in lab]) for i, k in enumerate(('y', 'game', 'turn', 'lineup', 'bot'))})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('train', 'score'))
    p.add_argument('--dir', required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--rows', type=int)
    p.add_argument('--nets', nargs='+')
    p.add_argument('--standardization', required=True, help='an exported v3 npz whose mean / sd every net uses')
    p.add_argument('--device', default='mps')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--marks', type=int, default=100, help='steps between validations')
    p.add_argument('--max-shards', type=int, default=None)
    a = p.parse_args()
    train(a) if a.mode == 'train' else score(a)
