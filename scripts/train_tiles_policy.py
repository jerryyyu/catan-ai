"""Train the t12s tiles value net with an added plan-ranking (policy) head (experiments/tiles-policy-head.json).

The network is the served t12s tile-token transformer (``arch_bakeoff.make_net('tiles')``, same features and
standardization), warm-started from the pinned t12s checkpoint, plus a ranking head on the same pooled global
token (``norm`` output): Linear(d, d), GELU, Linear(d, 1). The value head and its objective are unchanged.

Ranking data are the S0 bulk ``afterstates.npz`` rows (scripts/s0_recorder.py ``--afterstates``): the encoder rows
the released t12s scored for every plan of every contested searched Release 13 decision. A plan's score is the
weight-averaged head output over its rows (one row; or one per non-winning card of a development purchase, weighted
by the deck prior). A first move's logit is the logsumexp of its plans' scores (the prior slot ranks first moves:
``joint_rank.adjust``). The ranking loss is cross-entropy over the decision's distinct plan first moves to the
first move of the search's final choice (hard label; ``chosen`` in the sidecar). Decisions whose choice wins at
once are dropped (an infinite score needs no prior).

Joint loss per step: BCE(value batch) + lambda * CE(rank batch). With lambda = 0 the trunk and value head take
exactly the value_arms step (tests/test_tiles_policy_head.py).

    train_tiles_policy.py --config experiments/tiles-policy-head.json --runs runs --s0 runs/s0-bulk \\
        --out runs/tiles-policy-head-v1 --device mps
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arch_bakeoff as ab  # noqa: E402
import value_arms as va  # noqa: E402
from artifact_guard import producer_provenance as provenance, publish  # noqa: E402
from train_value_v2 import make_optimizer, symmetry_index  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / 'experiments' / 'tiles-policy-head.json'


# ------------------------------------------------------------------------------------------------ model
def make_policy_net(torch, size=None):
    """The t12s tiles value net (``.value``, state-dict compatible with value_arms checkpoints) plus ``.rank``."""
    nn = torch.nn

    class PolicyTiles(nn.Module):
        def __init__(self):
            super().__init__()
            self.value = ab.make_net(torch, 'tiles', ab.layout(), size=size)
            d = self.value.norm.normalized_shape[0]
            self.rank = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            self._pooled = None
            self.value.norm.register_forward_hook(lambda _m, _i, out: setattr(self, '_pooled', out))

        def forward(self, x):
            """(value logit, rank score) per row; one trunk pass."""
            v = self.value(x)
            r = self.rank(self._pooled).squeeze(-1)
            self._pooled = None
            return v, r

    return PolicyTiles()


# ------------------------------------------------------------------------------------------------ ranking loss
def menu_logits(torch, scores, weight, row_plan, plan_group, n_groups):
    """First-move logits: plan score = weighted mean of its rows' scores; group logit = logsumexp of its plans."""
    n_plans = len(plan_group)
    num = torch.zeros(n_plans, dtype=scores.dtype, device=scores.device).index_add(0, row_plan, scores * weight)
    den = torch.zeros(n_plans, dtype=scores.dtype, device=scores.device).index_add(0, row_plan, weight)
    plan = num / den
    peak = torch.full((n_groups,), -torch.inf, dtype=plan.dtype, device=plan.device)
    peak = peak.scatter_reduce(0, plan_group, plan, reduce='amax').detach()
    acc = torch.zeros(n_groups, dtype=plan.dtype, device=plan.device).index_add(0, plan_group, (plan - peak[plan_group]).exp())
    return acc.log() + peak


def menu_ce(torch, group_logits, group_decision, target_group, n_decisions):
    """Mean over decisions of -log softmax(first-move logits)[target]."""
    peak = torch.full((n_decisions,), -torch.inf, dtype=group_logits.dtype, device=group_logits.device)
    peak = peak.scatter_reduce(0, group_decision, group_logits, reduce='amax').detach()
    acc = torch.zeros(n_decisions, dtype=group_logits.dtype, device=group_logits.device)
    acc = acc.index_add(0, group_decision, (group_logits - peak[group_decision]).exp())
    return (acc.log() + peak - group_logits[target_group]).mean()


# ------------------------------------------------------------------------------------------------ data
def shard_dirs(s0_root, role):
    return sorted(p.parent for p in (Path(s0_root) / role).glob('*/manifest.json'))


def load_rank(dirs, seeds=None):
    """Ranking arrays over the contested decisions of S0 shard dirs (optionally only ``seeds``).

    Returns dict with row arrays ``x`` (float16), ``weight``, ``row_plan``; plan array ``plan_group``; group arrays
    ``group_decision``, ``group_move`` (menu index), ``group_prior`` (Release 13's 158k log prior at that move);
    decision arrays ``target_group``, ``game``, ``decision_index``, ``row_start``/``row_stop`` (rows are contiguous
    per decision) and ``plan_start``/``plan_stop``, ``group_start``/``group_stop``."""
    slices, weight, row_plan, plan_group = [], [], [], []
    g_dec, g_move, g_prior = [], [], []
    target, game, dindex, rspan, pspan, gspan = [], [], [], [], [], []
    n_rows = n_plans = n_groups = 0
    for d in dirs:
        manifest = json.loads((d / 'manifest.json').read_text())
        if not manifest.get('afterstates'):
            raise ValueError(f'{d}: shard recorded without --afterstates')
        rows = {(r['seed'], r['decision_index']): r for r in map(json.loads, (d / 'sidecar.jsonl').read_text().splitlines())}
        with np.load(d / 'afterstates.npz', allow_pickle=False) as a:
            arr = {k: a[k] for k in ('game', 'decision', 'plan', 'weight')}  # x is read once, in the fill pass
        if len(arr['game']) != manifest['afterstates']['rows']:
            raise ValueError(f'{d}: afterstates rows differ from the manifest')
        keys = np.stack([arr['game'], arr['decision']], 1)
        cuts = np.flatnonzero(np.any(keys[1:] != keys[:-1], 1)) + 1
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(keys)]):
            seed, di = int(keys[lo, 0]), int(keys[lo, 1])
            if seeds is not None and seed not in seeds:
                continue
            r = rows[seed, di]
            if r['chosen'] is None or r['plans'][r['chosen']]['raw'] == 'inf':
                continue
            plans = arr['plan'][lo:hi].astype(np.int64)
            present = sorted(set(plans.tolist()))
            local = {p: i for i, p in enumerate(present)}
            moves = list(dict.fromkeys(r['plans'][p]['first_move'] for p in present))
            if len(moves) < 2 or r['plans'][r['chosen']]['first_move'] not in moves:
                continue
            gid = {m: n_groups + i for i, m in enumerate(moves)}
            slices.append((d, lo, hi))
            weight.append(arr['weight'][lo:hi])
            row_plan.append(n_plans + np.array([local[p] for p in plans.tolist()], np.int64))
            plan_group.extend(gid[r['plans'][p]['first_move']] for p in present)
            for m in moves:
                g_dec.append(len(target))
                g_move.append(m)
                g_prior.append(next(float(p['log_prior']) for p in r['plans'] if p['first_move'] == m))
            target.append(gid[r['plans'][r['chosen']]['first_move']])
            game.append(seed)
            dindex.append(di)
            rspan.append((n_rows, n_rows + hi - lo))
            pspan.append((n_plans, n_plans + len(present)))
            gspan.append((n_groups, n_groups + len(moves)))
            n_rows += hi - lo
            n_plans += len(present)
            n_groups += len(moves)
    if not target:
        raise ValueError('no contested decisions')
    rs, ps, gs = (np.asarray(s, np.int64) for s in (rspan, pspan, gspan))
    x, at, current = None, 0, (None, None)
    for d, lo, hi in slices:  # one preallocated array: never two copies of the rank rows (Ultra RAM)
        if current[0] != d:
            with np.load(d / 'afterstates.npz', allow_pickle=False) as a:
                current = (d, a['x'])
        if x is None:
            x = np.empty((n_rows, current[1].shape[1]), current[1].dtype)
        x[at:at + hi - lo] = current[1][lo:hi]
        at += hi - lo
    return {'x': x, 'weight': np.concatenate(weight).astype(np.float32),
            'row_plan': np.concatenate(row_plan), 'plan_group': np.asarray(plan_group, np.int64),
            'group_decision': np.asarray(g_dec, np.int64), 'group_move': np.asarray(g_move, np.int64),
            'group_prior': np.asarray(g_prior, np.float64), 'target_group': np.asarray(target, np.int64),
            'game': np.asarray(game, np.int64), 'decision_index': np.asarray(dindex, np.int64),
            'row_start': rs[:, 0], 'row_stop': rs[:, 1], 'plan_start': ps[:, 0], 'plan_stop': ps[:, 1],
            'group_start': gs[:, 0], 'group_stop': gs[:, 1]}


def rank_batch(rank, decisions):
    """Local index arrays for a set of decisions (row order preserved): (rows, weight, row_plan, plan_group,
    group_decision, target_group, n_groups)."""
    decisions = np.sort(np.asarray(decisions, np.int64))
    rows = np.concatenate([np.arange(a, b) for a, b in zip(rank['row_start'][decisions], rank['row_stop'][decisions])])
    plans = np.concatenate([np.arange(a, b) for a, b in zip(rank['plan_start'][decisions], rank['plan_stop'][decisions])])
    groups = np.concatenate([np.arange(a, b) for a, b in zip(rank['group_start'][decisions], rank['group_stop'][decisions])])
    plan_local = np.full(int(plans.max()) + 1, -1, np.int64)
    plan_local[plans] = np.arange(len(plans))
    group_local = np.full(int(groups.max()) + 1, -1, np.int64)
    group_local[groups] = np.arange(len(groups))
    dec_local = np.full(int(decisions.max()) + 1, -1, np.int64)
    dec_local[decisions] = np.arange(len(decisions))
    return (rows, rank['weight'][rows], plan_local[rank['row_plan'][rows]], group_local[rank['plan_group'][plans]],
            dec_local[rank['group_decision'][groups]], group_local[rank['target_group'][decisions]], len(groups))


def rank_forward(torch, net, rank, decisions, mean, sd, device, perms=None, gen=None):
    """(first-move logits, local group_decision, local target_group, n_decisions) for ``decisions``."""
    rows, w, rp, pg, gd, tg, ng = rank_batch(rank, decisions)
    xb = ab.to_batch(torch, rank['x'], rows, mean, sd, device)
    if perms is not None:
        pick = torch.randint(0, len(perms), (len(rows),), generator=gen).to(device)
        xb = torch.gather(xb, 1, perms[pick])
    _, scores = net(xb)
    t = {k: torch.from_numpy(v).to(device) for k, v in (('w', w), ('rp', rp), ('pg', pg), ('gd', gd), ('tg', tg))}
    logits = menu_logits(torch, scores, t['w'].to(scores.dtype), t['rp'], t['pg'], ng)
    return logits, t['gd'], t['tg'], len(decisions)


def joint_loss(torch, net, xb, yb, wb, lam, rank_inputs=None):
    """BCE on the value batch (value_arms' weighted form) + lam * menu CE on the rank batch."""
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    v, _ = net(xb)
    loss = (bce(v, yb, reduction='none') * wb).sum() / wb.sum()
    rank_loss = None
    if rank_inputs is not None and lam:
        logits, gd, tg, nd = rank_inputs()
        rank_loss = menu_ce(torch, logits, gd, tg, nd)
        loss = loss + lam * rank_loss
    return loss, rank_loss


# ------------------------------------------------------------------------------------------------ train
def split_seeds(cfg, role):
    start, count = cfg['data']['s0_split'][role]
    return range(start, start + count)


def train(args, cfg):
    import torch
    common, spec = va.arm_spec(cfg, args.arm)
    rcfg = cfg['rank']
    epochs = args.epochs or common['epochs']
    torch.manual_seed(common['seed'])
    device = ab.device_of(torch, args.device)
    roots = va.check_roots(cfg, args.runs, spec['data'])
    (x, y, _phase, weight, val, select), ident = va.load(cfg, spec, roots, args.max_rows, common['seed'])
    fit_rows, val_rows = np.flatnonzero(~val), np.flatnonzero(val & select)
    train_seeds = split_seeds(cfg, 'train')
    hold = set(range(train_seeds.stop - rcfg['validation_games'], train_seeds.stop))
    dirs = shard_dirs(args.s0, 'train')
    if args.max_shards:
        dirs = dirs[:args.max_shards]
    rank = load_rank(dirs, seeds=set(train_seeds))
    rank_val = np.flatnonzero(np.isin(rank['game'], list(hold)))
    rank_fit = np.flatnonzero(~np.isin(rank['game'], list(hold)))
    if not len(fit_rows) or not len(val_rows) or not len(rank_fit) or not len(rank_val):
        raise ValueError('empty fit or validation rows')
    ref_path = Path(args.runs) / cfg['reference']['pt']
    if va.sha256(ref_path) != cfg['reference']['pt_sha256']:
        raise ValueError('reference checkpoint differs from the declared t12s')
    reference = torch.load(ref_path, weights_only=False, map_location='cpu')
    net = make_policy_net(torch, reference.get('size'))
    net.value.load_state_dict(reference['state'])
    mean, sd = reference['mean'], reference['sd']
    net = net.to(device)
    perms_cpu = symmetry_index(torch)
    perms, dmean, dsd = perms_cpu.to(device), mean.to(device), sd.to(device)
    batch, lam = common['batch'], float(rcfg['lambda'])
    per_epoch = (len(fit_rows) + batch - 1) // batch
    rank_per_step = max(1, -(-len(rank_fit) // per_epoch))  # one pass over the rank decisions per value epoch
    opt, sched = make_optimizer(torch, net, common, epochs * per_epoch)
    gen = torch.Generator().manual_seed(common['seed'])
    yt, wt = (torch.from_numpy(a.astype(np.float32)) for a in (y, weight))
    yv = y[val_rows].astype(np.float64)
    params = sum(p.numel() for p in net.parameters())
    print(json.dumps({'arm': args.arm, 'device': str(device), 'params': params, 'fit_rows': len(fit_rows),
                      'rank_fit_decisions': len(rank_fit), 'rank_val_decisions': len(rank_val),
                      'rank_rows': len(rank['x']), 'rank_per_step': rank_per_step, 'lambda': lam,
                      'epochs': epochs}), flush=True)
    best, history, started = None, [], time.monotonic()
    for epoch in range(epochs):
        net.train()
        sums = np.zeros(3)
        rank_order = rank_fit[torch.randperm(len(rank_fit), generator=gen).numpy()]
        for step, idx in enumerate(torch.randperm(len(fit_rows), generator=gen).split(batch)):
            rows = np.sort(fit_rows[idx.numpy()])
            xb = ab.to_batch(torch, x, rows, dmean, dsd, device)
            pick = torch.randint(0, len(perms_cpu), (len(rows),), generator=gen).to(device)
            xb = torch.gather(xb, 1, perms[pick])
            rt = torch.from_numpy(rows)
            chunk = rank_order[step * rank_per_step:(step + 1) * rank_per_step]
            inputs = (lambda c=chunk: rank_forward(torch, net, rank, c, dmean, dsd, device, perms, gen)) if len(chunk) else None
            loss, rank_loss = joint_loss(torch, net, xb, yt[rt].to(device), wt[rt].to(device), lam, inputs)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            sums += [loss.item(), 0. if rank_loss is None else rank_loss.item(), 1]
        p, _ = ab.score(torch, net.value, 'tiles', x, val_rows, dmean, dsd, device)
        rv = rank_metrics(torch, net, rank, rank_val, dmean, dsd, device)
        entry = {'epoch': epoch, 'train_loss': sums[0] / sums[2], 'train_rank_ce': sums[1] / sums[2],
                 'val_bce': ab.log_loss(p, yv), 'val_auc': ab.fast_auc(p, yv), 'val_rank_ce': rv['ce'],
                 'val_rank_top1': rv['top1'], 'seconds': time.monotonic() - started}
        entry['val_objective'] = entry['val_bce'] + lam * entry['val_rank_ce']
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if best is None or entry['val_objective'] < best[0]:
            best = (entry['val_objective'], epoch, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
    smoke = bool(args.max_rows or args.epochs or args.max_shards)
    state = best[2]
    path = args.out / f'{args.arm}.pt'
    args.out.mkdir(parents=True, exist_ok=True)
    blob = {'arm': 'tiles', 'value_arm': args.arm, 'state': {k[6:]: v for k, v in state.items() if k.startswith('value.')},
            'rank_state': {k[5:]: v for k, v in state.items() if k.startswith('rank.')}, 'mean': mean, 'sd': sd,
            'size': reference.get('size'), 'epoch': best[1], 'val_objective': best[0], 'config': cfg, 'train': ident,
            'rank_train': {'dirs': [str(d) for d in dirs], 'manifest_sha256': [va.sha256(d / 'manifest.json') for d in dirs],
                           'decisions': int(len(rank_fit)), 'validation_decisions': int(len(rank_val))},
            'params': params, 'smoke': smoke, 'init_from_sha256': cfg['reference']['pt_sha256'],
            'peak_rss_bytes': va.peak_rss(), 'provenance': provenance()}
    publish(path, lambda tmp: torch.save(blob, tmp))
    return {'arm': args.arm, 'chosen_epoch': best[1], 'history': history, 'params': params, 'device': str(device),
            'smoke': smoke, 'model_sha256': va.sha256(path), 'seconds': time.monotonic() - started,
            'peak_rss_bytes': va.peak_rss(), 'provenance': provenance()}


def rank_metrics(torch, net, rank, decisions, mean, sd, device, chunk=2048):
    """Mean CE and top-1 of the head's first-move distribution vs the search's choice over ``decisions``."""
    net.eval()
    ce = hit = 0.
    with torch.no_grad():
        for lo in range(0, len(decisions), chunk):
            logits, gd, tg, nd = rank_forward(torch, net, rank, decisions[lo:lo + chunk], mean, sd, device)
            ce += float(menu_ce(torch, logits, gd, tg, nd)) * nd
            best = torch.full((nd,), -torch.inf, dtype=logits.dtype, device=logits.device)
            best = best.scatter_reduce(0, gd, logits, reduce='amax')
            hit += float((logits[tg] >= best).sum())
    net.train()
    return {'ce': ce / len(decisions), 'top1': hit / len(decisions)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=DECL)
    parser.add_argument('--arm', default='tph')
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--s0', type=Path, required=True, help='S0 bulk root (runs/s0-bulk)')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max-rows', type=int, default=None, help='smoke only')
    parser.add_argument('--max-shards', type=int, default=None, help='smoke only')
    parser.add_argument('--epochs', type=int, default=None, help='smoke only')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    out = train(args, cfg)
    with (args.out / f'{args.arm}-train.json').open('x') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ('chosen_epoch', 'model_sha256', 'seconds')}))


if __name__ == '__main__':
    main()
