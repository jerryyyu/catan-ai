"""Offline size comparison for the value net: several sizes trained from scratch in lockstep on the same rows.

Every net in a run sees the same batches (rows, order, symmetry draw) under c02v's recipe (win BCE + 0.5 x margin
Huber / 5 + 0.25 x rank CE, AdamW, weight decay .05, dropout .1, batch 4096, 3% warmup then cosine to 0, one of 12
symmetries per row). Rows are whole shards of c02v's roots in one fixed random order (``order.json``, mode ``order``);
a run of N rows reads the first N, so smaller budgets are prefixes of larger ones. Each budget is its own run with its
own cosine, so its end point is comparable. Rows without ``final_vp`` (the five pre-loop roots) carry no auxiliary loss,
as in ``value_stream``. Research only: nothing here is served.

A run saves its state every ``--save-groups`` shard groups and the same command resumes it exactly at that group.
``--low stop`` exits (code 75) after three low-memory readings in a row; ``--low wait`` pauses instead.

    value_size.py order --dir WORK
    value_size.py train --dir WORK --name r24 --rows 24000000 --nets S:0.0014 M:0.0014 L:0.0007 --standardization C02V.npz
    value_size.py score --dir WORK --name r24 --standardization C02V.npz
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'scripts', ROOT / 'src', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SIZES = {'S': {}, 'M': {'d': 192, 'heads': 6, 'mlp': 384, 'layers': 5}, 'L': {'d': 256, 'heads': 8, 'mlp': 512, 'layers': 6}}
BATCH, DROP = 4096, .1
CONFIG = ROOT / 'experiments' / 'valtargets' / 'c02v.json'


def roots():
    """c02v's roots: {name: (shard folder, train split, shard games, validation games)}."""
    cfg = json.loads(CONFIG.read_text())
    out = {}
    for name, r in cfg['roots'].items():
        d = json.loads((ROOT / 'experiments' / r['declaration']).read_text())
        split = d['hosts'][r['host']]['split'] if 'hosts' in d else d['split']
        out[name] = (r['shards'], split, d['shard_games'], r.get('validation_games', cfg['common']['validation_games']))
    return out


def make_order(args):
    """All train shards of every root except those holding its validation games, shuffled once; validation and test
    shards from the two R20 roots only. Each entry is (folder, stem, npz sha256): every root's DONE.json must be the
    one c02v's training receipt records, its seal names each shard's digest, and ``load_shard`` checks it."""
    sealed = json.loads(Path(args.receipt).expanduser().read_text())['train'] if args.receipt else {}
    train, digest = [], {}
    for name, (folder, split, per, held) in roots().items():
        done = Path(args.runs).expanduser() / folder / 'DONE.json'
        if args.receipt:
            if sha(done) != sealed[name]['done_sha256']:
                raise SystemExit(f'{done} is not the seal c02v trained on')
            d = json.loads(done.read_text())
            digest[folder] = d['shards'] if 'shards' in d else {k: v['npz'] for k, v in d['shard_files_sha256'].items()}
        n = split['train'][1]
        train += [(folder, f'train-{i:04d}') for i in range(n // per) if (i + 1) * per <= n - held]
    random.Random(0).shuffle(train)
    u, m = 'value-data-r20-500k-ultra', 'value-data-r20-500k-mini'
    path = Path(args.dir) / 'order.json'
    order = {'train': train, 'val': [(u, 'train-0413'), (m, 'train-0052')],
             'test': [(u, f'test-{i:04d}') for i in range(22)] + [(m, f'test-{i:04d}') for i in range(3)]}
    order = {k: [[f, t, digest[f][t] if args.receipt else None] for f, t in v] for k, v in order.items()}
    if path.exists():                                              # a restart: the same sealed order, or refuse
        if json.loads(path.read_text()) != order:
            raise SystemExit(f'{path} is not the order these seals give')
        return
    write_json(path, order)


def shard_path(args, folder, stem, digest=None):
    return str(Path(args.runs).expanduser() / folder / f'{stem}.npz'), digest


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


def load_shard(shard):
    from v3_columns import extend_columns
    path, digest = shard
    raw = Path(path).read_bytes()
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'{path} differs from its sealed digest')
    with np.load(io.BytesIO(raw)) as z:
        x = z['x'] if z['x'].shape[1] == 1797 else extend_columns(z['x'], z['ctx'])
        n = len(x)
        if 'final_vp' in z.files:
            fv = z['final_vp'].astype(np.float32)
            margin, rank = fv[:, 0] - fv[:, 1:].max(1), z['rank'].astype(np.int64) - 1
        else:
            margin, rank = np.full(n, np.nan, np.float32), np.full(n, -1, np.int64)
        side = [z[k] if k in z.files else np.full(n, -1) for k in ('game', 'turn', 'lineup', 'bot')]
        ic = int_columns()
        u = x[:, ic]
        if not ((u == 0) | (u == 1)).all():
            raise ValueError(f'{path}: a flag column holds another value')
        return (u.astype(np.uint8), x[:, ~ic], z['y'].astype(np.float32), margin, rank, *side)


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
                split = lambda a, b=b, d=d: a.view(b, -1, self.nh, d // self.nh).transpose(1, 2)
                o = F.scaled_dot_product_attention(split(q), split(k), split(v), dropout_p=p)
                h = (h[:, -1:] if last else h) + F.dropout(l.self_attn.out_proj(o.transpose(1, 2).reshape(b, -1, d)), p)
                f = F.dropout(F.relu(l.linear1(l.norm2(h))), p)
                h = h + F.dropout(l.linear2(f), p)
            r = n.norm(h[:, -1])
            return n.head(r)[:, 0], self.margin(r)[:, 0], self.rank(r)
    return Net()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def free_gb():
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout.splitlines()
    page = int(out[0].split('page size of ')[1].split()[0])
    want = ('Pages free', 'Pages inactive', 'Pages speculative')
    return sum(int(x.split(':')[1].strip(' .')) for x in out if x.startswith(want)) * page / 1e9


def guard(torch, dev, args):
    """Keep ``--min-free-gb`` free (free + inactive + speculative) for everything else on the host."""
    if free_gb() >= args.min_free_gb:
        return 0
    if dev.type == 'mps':
        torch.mps.empty_cache()
    low = waited = 0
    while free_gb() < args.min_free_gb:
        low += 1
        if args.low == 'stop' and low >= 3:
            print(json.dumps({'stopped_low_memory_gb': round(free_gb(), 2)}), flush=True)
            os._exit(75)   # the feed's worker processes are daemons of this process
        time.sleep(10)
        waited += 10
    return waited


class Feed:
    """Groups of ``--group`` shards read by worker processes, one group ahead."""

    def __init__(self, args, shards):
        import multiprocessing as mp
        self.pool, self.size = mp.get_context('spawn').Pool(args.workers), args.group
        self.paths = [shard_path(args, *s) for s in shards]

    def __iter__(self):
        groups = [self.paths[i:i + self.size] for i in range(0, len(self.paths), self.size)]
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


def recipe(args):
    """What identifies a run: any difference refuses a resume or a reuse."""
    return {'rows': args.rows, 'nets': args.nets, 'seed': args.seed, 'group': args.group, 'micro': args.micro,
            'dropout': DROP, 'order': sha(Path(args.dir) / 'order.json'), 'standardization': sha(args.standardization)}


def write_json(path, obj):
    tmp = Path(f'{path}.tmp')
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def check(args):
    """Exit 0 when the run is finished under exactly this recipe with its nets and scores intact, 3 when training
    is still to do, 4 when only scoring is; refuses (1) a finished run of another recipe."""
    out = Path(args.dir) / 'runs' / args.name
    if not (out / 'DONE.json').exists():
        sys.exit(3)
    done = json.loads((out / 'DONE.json').read_text())
    if {k: done.get(k) for k in recipe(args)} != recipe(args):
        raise SystemExit(f'{out} was trained under another recipe')
    if {p.name: sha(p) for p in out.glob('*.pt')} != done['files']:
        raise SystemExit(f'{out}: a net differs from its receipt')
    if not (out / 'scores.npz').exists():
        sys.exit(4)
    bound(args, out / 'scores.npz', done['files'])


def bound(args, path, files):
    """The arrays of a scores file, refused unless it was made by these nets over this row order."""
    z = np.load(path)
    meta = json.loads(str(z['meta']))
    if meta['order'] != sha(Path(args.dir) / 'order.json') or (files is not None and meta['files'] != files):
        raise SystemExit(f'{path} was scored from other nets or another row order')
    return z, meta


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
    val = [np.concatenate(c) for c in zip(*[load_shard(shard_path(args, *v))[:5] for v in order['val']])]
    vi = np.sort(np.random.default_rng(0).choice(len(val[2]), args.val_rows, replace=False))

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
    key = recipe(args)
    if state.exists():
        ck = torch.load(state, map_location='cpu', weights_only=False)
        if ck['key'] != key:
            raise SystemExit(f'{state} belongs to another run: {ck["key"]}')
        torch.set_rng_state(ck['rng'])
        if dev.type == 'mps':
            torch.mps.set_rng_state(ck['mps_rng'])
        for s in nets:
            nets[s].load_state_dict(ck['nets'][s])
            opts[s].load_state_dict(ck['opts'][s])
        gen.set_state(ck['gen'])
        done_groups, step, history, spent = ck['groups'], ck['step'], ck['history'], ck['seconds']
    feed = Feed(args, order['train'][done_groups * args.group:])
    t0, at = time.time(), step
    waited, marks = 0, args.marks
    next_mark = (step // marks + 1) * marks
    for g in feed:
        for idx in torch.randperm(len(g[2]), generator=gen).split(BATCH):
            if len(idx) < BATCH or step >= steps:
                break
            if step % 20 == 0:
                waited += guard(torch, dev, args)
            rows = np.sort(idx.numpy())
            x = batch_x(g[0], g[1], rows, cols, torch, dev, mean, sd)
            x = torch.gather(x, 1, perms[torch.randint(0, 12, (BATCH,), generator=gen).to(dev)])
            y, mg, rk = (torch.from_numpy(c[rows]).to(dev) for c in g[2:5])
            has = (rk >= 0).float()
            total, mg, rk = has.sum().clamp_min(1), torch.nan_to_num(mg), rk.clamp_min(0)
            for s, n in nets.items():
                for q in opts[s].param_groups:
                    q['lr'] = spec[s] * lam(step)
                opts[s].zero_grad()
                for a in range(0, BATCH, args.micro):
                    c = slice(a, a + args.micro)
                    w, m, r = n(x[c])
                    aux = .5 * F.huber_loss(m, mg[c] / 5, reduction='none') + .25 * F.cross_entropy(r, rk[c], reduction='none')
                    (F.binary_cross_entropy_with_logits(w, y[c], reduction='sum') / BATCH
                     + (aux * has[c]).sum() / total).backward()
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
        if done_groups % args.save_groups == 0:
            tmp = out / 'state.tmp'
            torch.save({'key': key, 'rng': torch.get_rng_state(),
                        'mps_rng': torch.mps.get_rng_state() if dev.type == 'mps' else None,
                        'nets': {s: n.state_dict() for s, n in nets.items()}, 'opts': {s: o.state_dict() for s, o in
                        opts.items()}, 'gen': gen.get_state(), 'groups': done_groups, 'step': step, 'history': history,
                        'seconds': spent + time.time() - t0}, tmp)
            os.replace(tmp, state)
    feed.pool.terminate()
    if step < steps:
        raise SystemExit(f'ran out of rows at step {step} of {steps}')
    for s, n in nets.items():
        torch.save({'size': s.split(':')[0], 'lr': spec[s], 'state': {k: v.cpu() for k, v in n.state_dict().items()}},
                   out / f'{s.replace(":", "_")}.pt')
    write_json(out / 'DONE.json', {
        'rows_trained': steps * BATCH, 'files': {p.name: sha(p) for p in out.glob('*.pt') if p != state},
        **key, 'torch': torch.__version__, 'threads': {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')},
        'head': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
        'history': history, 'params': {s: sum(p.numel() for p in n.net.parameters()) for s, n in nets.items()}})
    state.unlink(missing_ok=True)


LABELS = ('y', 'game', 'turn', 'lineup', 'bot')


def add_rows(digest, entry, labels):
    """Fold one test shard (its order entry and label arrays) into the digest that binds scores to their rows."""
    digest.update(json.dumps(entry).encode())
    for a in labels:
        digest.update(np.ascontiguousarray(a).tobytes())


def score(args):
    """Win logits of every net of a run on every held-out test row, in one file with those rows' labels, a digest of
    the rows and labels, and the digests of the nets and the row order (``scores.npz``, published atomically)."""
    torch, dev, mean, sd, cols, _ = setup(args)
    order = json.loads((Path(args.dir) / 'order.json').read_text())
    out = Path(args.dir) / 'runs' / args.name
    out.mkdir(parents=True, exist_ok=True)
    nets, files = {}, {}
    if args.export:                                                # an exported net (c02v) in place of a trained run
        z = np.load(args.export)
        nets = {'c02v': make_net(torch, 'S').to(dev).eval()}
        nets['c02v'].net.load_state_dict({**{k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('w:')},
                                          **{k: torch.from_numpy(z[k]) for k in ('tidx', 'pidx', 'gidx', 'types')}})
        files = {'export': sha(args.export)}
    else:
        for p in sorted(out.glob('*.pt')):
            if p.stem != 'state':
                ck = torch.load(p, map_location='cpu', weights_only=False)
                nets[p.stem] = make_net(torch, ck['size']).to(dev).eval()
                nets[p.stem].load_state_dict(ck['state'])
                files[p.name] = sha(p)
    got, lab, rows = {s: [] for s in nets}, [], hashlib.sha256()
    for r in order['test']:
        d = load_shard(shard_path(args, *r))
        part = [d[2], *d[5:9]]
        add_rows(rows, r, part)
        lab.append(part)
        with torch.no_grad():
            for a in range(0, len(d[2]), 2000):
                x = batch_x(d[0], d[1], np.arange(a, min(a + 2000, len(d[2]))), cols, torch, dev, mean, sd)
                for s, n in nets.items():
                    got[s].append(n(x)[0].float().cpu().numpy())
    meta = {'files': files, 'order': sha(Path(args.dir) / 'order.json'), 'rows': rows.hexdigest()}
    tmp = out / 'scores.tmp.npz'
    np.savez(tmp, meta=json.dumps(meta), **{f'net:{s}': np.concatenate(v) for s, v in got.items()},
             **{k: np.concatenate([x[i] for x in lab]) for i, k in enumerate(LABELS)})
    os.replace(tmp, out / 'scores.npz')


def boot(d, game, draws=2000, seed=31):
    """(mean, one-sided 1% bound, 95% interval) of per-row differences, resampled by game."""
    u, inv = np.unique(game, return_inverse=True)
    t, c = np.bincount(inv, d), np.bincount(inv).astype(np.float64)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))
        out.append((w @ t) / (w @ c))
    q = np.percentile(out, [1, 2.5, 97.5])
    return {'gain': float(d.mean()), 'lcb99': float(q[0]), 'ci95': [float(q[1]), float(q[2])], 'rows': len(d)}


PHASES = ((0, 20), (20, 40), (40, 60), (60, 10 ** 6))


def report(args):
    """Log-loss gain (S minus the other net; positive is better) of every net of a run over its S net and over c02v
    (``--reference`` scores), overall, at GoodSettler tables (lineup 1, one of our seats), by phase and seat type."""
    out = Path(args.dir) / 'runs' / args.name
    t, meta = bound(args, out / 'scores.npz', json.loads((out / 'DONE.json').read_text())['files'])
    y, game = t['y'].astype(np.float64), t['game']
    logit = {k[4:]: t[k].astype(np.float64) for k in t.files if k.startswith('net:')}
    base = {'S': next(k for k in logit if k.startswith('S'))}
    if args.reference:
        ref, other = bound(args, args.reference, None)
        if other['rows'] != meta['rows'] or not all(np.array_equal(ref[k], t[k]) for k in LABELS):
            raise SystemExit(f'{args.reference} covers other rows or labels')
        logit['c02v'] = ref['net:c02v'].astype(np.float64)
        base['c02v'] = 'c02v'
    bce = {k: np.logaddexp(0, v) - y * v for k, v in logit.items()}
    cuts = {'all': np.ones(len(y), bool), 'gs3': t['lineup'] == 1, 'gs3 our seat': (t['lineup'] == 1) & (t['bot'] == 0),
            **{f'turn {a}-{b if b < 10 ** 6 else ""}': (t['turn'] >= a) & (t['turn'] < b) for a, b in PHASES}}
    rep = {'loss': {k: {c: float(v[m].mean()) for c, m in cuts.items()} for k, v in bce.items()}, 'gain': {}}
    for b, bk in base.items():
        for k in bce:
            if k != bk:
                rep['gain'][f'{k} over {b}'] = {c: boot((bce[bk] - bce[k])[m], game[m]) for c, m in cuts.items()}
    write_json(out / 'report.json', rep)
    print(json.dumps({k: {c: round(v[c]['gain'], 5) for c in v} for k, v in rep['gain'].items()}, indent=1))


def choose(args):
    """The validation-best rate of each size in a finished run, as ``--nets`` arguments."""
    h = json.loads((Path(args.dir) / 'runs' / args.name / 'DONE.json').read_text())['history'][-1]['val']
    print(' '.join(min((k for k in h if k.startswith(z)), key=h.get) for z in SIZES if any(k.startswith(z) for k in h)))


def rates(args):
    """Each size's rate from the Mini search (``--search``: its last validation losses) and half of it."""
    val = json.loads(Path(args.search).read_text())['val']
    out = []
    for size in 'SML':
        lr = float(min((k for k in val if k.startswith(size)), key=val.get).split(':')[1])
        out += [f'{size}:{lr:g}', f'{size}:{lr / 2:g}']
    print(' '.join(out))


def go(args):
    """Exit 0 when M or L gains at least 0.0005 over S on all test rows (the declared reason to go on), else 3."""
    g = json.loads((Path(args.dir) / 'runs' / args.name / 'report.json').read_text())['gain']
    best = max(v['all']['gain'] for k, v in g.items() if k.endswith('over S') and k[0] in 'ML')
    print(json.dumps({'best_gain': best, 'go': best >= .0005}))
    sys.exit(0 if best >= .0005 else 3)


def main(extra=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('order', 'train', 'check', 'score', 'report', 'rates', 'choose', 'go', *(extra or {})))
    p.add_argument('--dir')
    p.add_argument('--name')
    p.add_argument('--runs', default='~/catan-rank/runs', help='folder of the shard roots')
    p.add_argument('--rows', type=int)
    p.add_argument('--nets', nargs='+')
    p.add_argument('--standardization', help='an exported v3 npz whose mean / sd every net uses')
    p.add_argument('--receipt', help="order: c02v's training receipt, which seals every root")
    p.add_argument('--search', default=str(ROOT / 'experiments' / 'valtargets' / 'value-size-rates.json'),
                   help='rates: the Mini search result')
    p.add_argument('--export', help='score: this exported npz instead of the run\'s nets')
    p.add_argument('--against', help='value_corner compare: the size run')
    p.add_argument('--reference', help="report: another run's scores.npz, one net (c02v)")
    p.add_argument('--device', default='mps')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--marks', type=int, default=100, help='steps between validations')
    p.add_argument('--val-rows', type=int, default=60_000, help='rows per validation')
    p.add_argument('--group', type=int, default=8, help='shards shuffled together')
    p.add_argument('--micro', type=int, default=1024)
    p.add_argument('--save-groups', type=int, default=2)
    p.add_argument('--min-free-gb', type=float, default=8.6, help='8.6 GB is 8 GiB')
    p.add_argument('--low', choices=('stop', 'wait'), default='stop')
    a = p.parse_args()
    {'order': make_order, 'train': train, 'check': check, 'score': score, 'report': report, 'rates': rates, 'choose': choose,
     'go': go, **(extra or {})}[a.mode](a)


if __name__ == '__main__':
    main()
