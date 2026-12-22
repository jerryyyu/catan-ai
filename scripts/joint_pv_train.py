"""Train the joint policy + value network (``joint_pv``) on search moves and game results.

* policy: cross-entropy on the search's final move over the legal actions (``joint_pv_extract`` rows);
* value: P(win) from game results, on end-of-turn rows of the producer's value shards (``--value-root``: v2 rows +
  context, any number of games), the positions the search scores its plans with, each row about once; and on a fixed
  ``--decision-value`` share of the decisions. One result repeats over about 100 decisions of a seat, and training
  on all of them for several epochs memorizes games (held-out end-of-turn log loss 0.482 -> 0.608 after one epoch).
  The end-of-turn target blends the result with the incumbent's P(win) (``--teacher``).

  c01vm's two auxiliary heads (final victory-point margin and finishing rank) train beside it and are never served.

Coverage. Every decision is trained on once per epoch and every end-of-turn row once per run. The batch sizes follow from
the inventory, never the reverse: an epoch has as many steps as its decisions need, and its share of the value rows is
spread evenly over those steps, partial batches included. The training loop marks each row it uses (``Ledger``) and
fails unless every count is exactly one. Parts are checked against their extraction receipts first (``inventory``).

Held-out value gate. After every epoch the value half is compared with ``--incumbent`` (the served value export) on the
same held-out end-of-turn rows: mean log-loss difference with a game-clustered 95% interval. ``value_ok`` needs the
interval's upper end at or below ``VALUE_MARGIN``. A network whose last epoch is not ``value_ok`` ships its policy half
only; the search then keeps the incumbent's value (``make_search_c01vm_seat``).

Both losses update one trunk, which starts from the ``--incumbent`` net unless ``--init`` names another. The trunk and value head use ``--lr-trunk``,
the new heads ``--lr-head``; one cosine schedule. Validation parts are named explicitly and never trained on.

    python scripts/joint_pv_train.py --data OUT --val test-0000 --value-root ROOT \\
        --incumbent checkpoints/value-c02v --run runs/jpv-2 --epochs 2
"""
from __future__ import annotations

import argparse
import concurrent.futures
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

VALUE_MARGIN = 0.0005   # held-out log loss the value half may lose to the incumbent (upper 95% bound)
DECISION_VALUE_WEIGHT = 0.25   # loss weight of the few decisions that carry a value target
AUX = {'margin': {'weight': 0.5, 'scale': 5.0}, 'rank': {'weight': 0.25}}   # c01vm's and c02v's


def load_part(np, path, decision_value=0.0):
    """One decision part. ``weight`` scales a decision's policy loss: the part's own column, else 1 for all."""
    with np.load(path) as z:
        out = {k: z[k] for k in ('x', 'legal', 'label', 'win', 'phase')}
        out['weight'] = z['weight'].astype(np.float32) if 'weight' in z.files else np.ones(len(out['label']), np.float32)
    # the same few decisions carry a value target in every epoch
    pick = np.random.default_rng(zlib.crc32(str(path.resolve()).encode()))
    out['valued'] = pick.random(len(out['label'])) < decision_value
    return out


def load_value(np, path):
    """One producer shard's end-of-turn rows: x [n, 1797 + EXTRA], result, margin, rank index and game."""
    from scripts.value_stream import aux_targets
    from scripts.vpto_perf_v3_columns import extend_columns
    with np.load(path) as z:
        arrays = {k: z[k] for k in ('x', 'ctx', 'y', 'game', 'final_vp', 'rank')}
    want = json.loads(path.with_suffix('.json').read_text())['rows']
    if len(arrays['y']) != want:
        raise ValueError(f'{path}: {len(arrays["y"])} rows, its receipt says {want}')
    v3 = extend_columns(arrays['x'], arrays['ctx'], build_dir=ROOT / 'runs/v3-end-turn-batch')
    margin, rank = aux_targets(arrays, np.arange(len(v3)))
    return {'x': np.concatenate([v3, np.zeros((len(v3), jp.EXTRA), np.float16)], 1), 'y': arrays['y'],
            'margin': margin, 'rank': rank, 'game': arrays['game']}


def finished(folder):
    """The parts of one finished extraction request, refused when the folder holds more, fewer or other parts."""
    from joint_pv_extract import file_sha256, folder_parts
    done = folder / 'DONE.json'
    if not done.exists():
        raise ValueError(f'{folder}: extraction has not finished (no DONE.json)')
    seal = json.loads(done.read_text())
    if seal['request_sha256'] != file_sha256(folder / 'EXTRACT.json') or folder_parts(folder) != sorted(seal['parts']):
        raise ValueError(f'{folder}: its parts are not exactly the finished request\'s')
    return [folder / f'{name}.npz' for name in sorted(seal['parts'])], seal['parts']


def inventory(folders):
    """{part: rows} over every folder, refused unless each receipt names exactly its part's bytes and no two parts,
    training or validation, share a game: slices of one replay file may touch but not overlap."""
    from joint_pv_extract import file_sha256
    rows, slices = {}, {}
    for folder in folders:
        files, digests = finished(folder)
        for path in files:
            receipt = path.with_suffix('.json')
            if not receipt.exists():
                raise ValueError(f'{path}: no extraction receipt')
            r = json.loads(receipt.read_text())
            if (not {'source', 'slice', 'output_sha256', 'rows'} <= r.keys()
                    or not digests[path.stem] == r['output_sha256'] == file_sha256(path)):
                raise ValueError(f'{path}: its receipt does not describe this file')
            slices.setdefault(r['source']['replays.jsonl.gz'], []).append((*r['slice'], path))
            rows[path] = r['rows']
    for spans in slices.values():
        spans.sort(key=lambda t: t[:2])
        for (_, end, a), (start, _, b) in zip(spans, spans[1:]):
            if start < end:
                raise ValueError(f'{a} and {b} hold the same games')
    return rows


class Ledger:
    """How often each row of an inventory of files was used; ``check`` needs exactly once."""

    def __init__(self, np, names, rows):
        self.np, self.names, self.rows = np, [str(n) for n in names], list(rows)
        self.start = dict(zip(self.names, np.cumsum([0, *self.rows])[:-1].tolist()))
        self.used = np.zeros(sum(self.rows), np.uint8)

    def mark(self, at):
        self.np.add.at(self.used, at, 1)

    def check(self, what):
        out = {}
        for name, n in zip(self.names, self.rows):
            used = self.used[self.start[name]:self.start[name] + n]
            if len(used) != n or not (used == 1).all():
                raise RuntimeError(f'{what} {name}: {int((used == 0).sum())} rows unused, '
                                   f'{int((used > 1).sum())} used more than once, of {n}')
            out[name] = n
        return out


def plan(np, rows, group, n_policy, seed):
    """(order of the parts, decisions per step) of one epoch: groups of parts shuffled together, tails included."""
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    sizes = []
    for lo in range(0, len(order), group):
        left = sum(rows[i] for i in order[lo:lo + group])
        sizes += [n_policy] * (left // n_policy) + ([left % n_policy] if left % n_policy else [])
    return order, sizes


def value_rows(np, value_files, starts, sizes, rng, stop):
    """Batches of ``sizes`` rows over the shards in order, each shard shuffled; every row once, ``at`` its ledger index."""
    shards, held, pos = iter(value_files), None, 0
    for n in sizes:
        while held is None or len(held['at']) - pos < n:
            path = next(shards)
            part = load_value(np, path)
            part['at'] = starts[str(path)] + np.arange(len(part['y']))
            order = rng.permutation(len(part['y']))
            part = {k: v[order] for k, v in part.items()}
            held = part if held is None else {k: np.concatenate([held[k][pos:], v]) for k, v in part.items()}
            pos = 0
        if stop.is_set():
            return
        yield {k: v[pos:pos + n] for k, v in held.items()}
        pos += n


def stream(np, files, order, sizes, starts, value_files, value_starts, value_total, load, group, seed, out, stop):
    """Producer thread for one epoch: (decisions, end-of-turn rows) per step; None ends the epoch. ``load(path)`` reads a
    decision part (``load_part``)."""
    rng = np.random.default_rng(seed)
    cuts = np.linspace(0, value_total, len(sizes) + 1).round().astype(int)
    values = value_rows(np, value_files, value_starts, np.diff(cuts).tolist(), rng, stop) if value_total else None
    steps = iter(sizes)
    with concurrent.futures.ThreadPoolExecutor(min(group, 6)) as pool:
        for lo in range(0, len(order), group):
            chosen = [files[i] for i in order[lo:lo + group]]
            parts = list(pool.map(load, chosen))
            for path, d in zip(chosen, parts):
                d['at'] = starts[str(path)] + np.arange(len(d['label']))
            data = {k: np.concatenate([p[k] for p in parts]) for k in ('x', 'legal', 'label', 'win', 'valued', 'weight', 'at')}
            del parts
            idx, s = rng.permutation(len(data['label'])), 0
            while s < len(idx):
                if stop.is_set():
                    return
                n = next(steps)
                i = np.sort(idx[s:s + n])
                s += n
                ends = next(values) if values else None
                out.put(({k: v[i] for k, v in data.items()}, ends if ends and len(ends['y']) else None))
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


def policy_loss(torch, logits, label, weight):
    """Weighted mean cross-entropy; equal weights give the plain mean."""
    loss = torch.nn.functional.cross_entropy(logits, label, reduction='none')
    return (loss * weight).sum() / weight.sum().clamp_min(1e-6)


def unpack(torch, np, legal, device):
    return torch.from_numpy(np.unpackbits(legal, 1)[:, :jp.N_ACTIONS].astype(bool)).to(device)


def evaluate(torch, np, net, files, value, incumbent, device, batch=2048):
    """Held-out policy cross-entropy and top-1 agreement by phase, and the value gate against ``incumbent`` (its log
    loss per row of ``value``)."""
    net.eval()
    hit, ce, phases = [], [], []
    with torch.inference_mode():
        for path in files:
            d = load_part(np, path)
            for s in range(0, len(d['label']), batch):
                sl = slice(s, s + batch)
                p, _ = net(torch.from_numpy(d['x'][sl].astype(np.float32)).to(device))
                p = p.masked_fill(~unpack(torch, np, d['legal'][sl], device), -1e9).log_softmax(-1).cpu().numpy()
                lab = d['label'][sl]
                hit.append(p.argmax(1) == lab)
                ce.append(-p[np.arange(len(lab)), lab])
                phases.append(d['phase'][sl])
    loss = value_loss(torch, np, net, value, device, batch)
    net.train()
    hit, ce, phases = (np.concatenate(a) for a in (hit, ce, phases))
    return {'top1': float(hit.mean()), 'ce': float(ce.mean()), 'value': value_gate(np, loss, incumbent, value['game']),
            'by_phase': {jp.PHASES[k]: [int((phases == k).sum()), round(float(hit[phases == k].mean()), 4),
                                        round(float(ce[phases == k].mean()), 4)] for k in np.unique(phases)}}


def value_loss(torch, np, net, value, device, batch=2048):
    """Per-row log loss of the value half on end-of-turn rows."""
    out = []
    with torch.inference_mode():
        for s in range(0, len(value['y']), batch):
            v = net.value(net.tokens(torch.from_numpy(value['x'][s:s + batch].astype(np.float32)).to(device)))
            y = torch.from_numpy(value['y'][s:s + batch].astype(np.float32)).to(device)
            out.append(torch.nn.functional.binary_cross_entropy_with_logits(v, y, reduction='none').cpu().numpy())
    return np.concatenate(out)


def value_gate(np, loss, incumbent, games):
    """Mean log-loss difference to the incumbent with a normal 95% interval over games (rows of a game share a result)."""
    _, at = np.unique(games, return_inverse=True)
    diff = (loss - incumbent).astype(np.float64)
    total, size = np.bincount(at, diff), np.bincount(at)
    mean = total.sum() / size.sum()
    n = len(size)
    se = float(np.sqrt(((total - mean * size) ** 2).sum() * n / (n - 1)) / size.sum())
    return {'log_loss': float(loss.mean()), 'incumbent': float(incumbent.mean()), 'diff': float(mean),
            'ci95': [float(mean - 1.96 * se), float(mean + 1.96 * se)], 'games': n,
            'value_ok': bool(mean + 1.96 * se <= VALUE_MARGIN)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, nargs='+', required=True)
    ap.add_argument('--val', nargs='+', required=True, help='part name prefixes held out')
    ap.add_argument('--value-root', type=Path, nargs='+', required=True)
    ap.add_argument('--value-val', type=int, default=8, help='held-out value shards per root (its test split)')
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--incumbent', required=True, help='served value export: starting net, gate and teacher')
    ap.add_argument('--init', help='start from this value export or joint checkpoint (.pt) instead of --incumbent')
    ap.add_argument('--group', type=int, default=3, help='decision parts shuffled together')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=768, help='decisions per step; value rows come on top')
    ap.add_argument('--decision-value', type=float, default=0.02)
    ap.add_argument('--teacher', type=float, default=0.5, help="weight of the incumbent's P(win) in the target")
    ap.add_argument('--value-weight', type=float, default=1.0)
    ap.add_argument('--lr-trunk', type=float, default=2e-4)
    ap.add_argument('--lr-head', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=28000)
    ap.add_argument('--device', default='mps')
    args = ap.parse_args(argv)
    import numpy as np
    import torch
    from scripts.value_stream import aux_loss, make_aux
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    args.run.mkdir(parents=True)
    rows = inventory(args.data)
    val = [p for p in rows if p.name.startswith(tuple(args.val))]
    files = [p for p in rows if p not in val]
    counts = [rows[p] for p in files]
    value_files = [p for root in args.value_root for p in sorted(root.glob('train-*.npz'))]
    random.Random(args.seed).shuffle(value_files)
    held = [load_value(np, p) for root in args.value_root for p in sorted(root.glob('test-*.npz'))[:args.value_val]]
    value = {k: np.concatenate([h[k][::3] for h in held]) for k in ('x', 'y', 'game')}
    del held
    args.init = args.init or args.incumbent
    joint = args.init.endswith('.pt')
    net = jp.make_net(torch, None if joint else args.init)
    if joint:
        net.load_state_dict(torch.load(args.init, map_location='cpu', weights_only=True)['state'])
    net.to(args.device)
    teacher = jp.make_net(torch, args.incumbent).to(args.device).eval()
    known_loss = value_loss(torch, np, teacher, value, args.device)
    heads = make_aux(torch, 128, AUX).to(args.device)
    new = [p for n, p in net.named_parameters() if n.startswith(('p_', 'extra'))]
    old = [p for n, p in net.named_parameters() if not n.startswith(('p_', 'extra'))]
    opt = torch.optim.AdamW([{'params': old, 'lr': args.lr_trunk}, {'params': new + list(heads.parameters()), 'lr': args.lr_head}],
                            weight_decay=0.01)
    base = [g['lr'] for g in opt.param_groups]
    value_counts = [json.loads(p.with_suffix('.json').read_text())['rows'] for p in value_files]
    ends_used = Ledger(np, value_files, value_counts)
    plans = [plan(np, counts, args.group, args.batch, args.seed + epoch) for epoch in range(args.epochs)]
    total = sum(len(sizes) for _, sizes in plans)
    log = {'args': {k: str(v) for k, v in vars(args).items()}, 'train_rows': sum(counts), 'value_rows': sum(value_counts), 'steps': total, 'parts': len(files),
           'value_files': [str(p) for p in value_files], 'aux': AUX,
           'part_files': [str(p.resolve()) for p in files + val],
           'val': [p.name for p in val], 'start': evaluate(torch, np, net, val, value, known_loss, args.device), 'epochs': []}
    print(json.dumps(log['start']), flush=True)
    step, t0 = 0, time.time()
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    for epoch in range(args.epochs):
        q, stop = queue.Queue(8), threading.Event()
        order, sizes = plans[epoch]
        decisions = Ledger(np, files, counts)
        mine = slice(epoch, None, args.epochs)   # each value shard belongs to one epoch
        threading.Thread(target=produce, daemon=True, args=(
            np, files, order, sizes, decisions.start, value_files[mine], ends_used.start, sum(value_counts[mine]),
            lambda path: load_part(np, path, args.decision_value), args.group, args.seed + epoch, q, stop)).start()
        run_p = run_v = seen = 0.
        for d, ends in batches(q):
            n = len(d['label'])
            decisions.mark(d['at'])
            if ends:
                ends_used.mark(ends['at'])
            scale = min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1)))
            for g, b in zip(opt.param_groups, base):
                g['lr'] = b * max(scale, 0.01)
            put = lambda a, t=np.float32: torch.from_numpy(np.asarray(a).astype(t)).to(args.device)  # noqa: E731
            xb = put(np.concatenate([d['x'], ends['x']]) if ends else d['x'])
            h = net.tokens(xb)
            p = net.policy(h[:n]).masked_fill(~unpack(torch, np, d['legal'], args.device), -1e9)
            lp = policy_loss(torch, p, put(d['label'], np.int64), put(d['weight']))
            v = net.value(h)
            on = put(d['valued'])
            lv = DECISION_VALUE_WEIGHT * (bce(v[:n], put(d['win']), reduction='none') * on).sum() / on.sum().clamp_min(1)
            if ends:
                with torch.no_grad():
                    known = teacher.value(teacher.tokens(xb[n:])).sigmoid()
                lv = lv + bce(v[n:], (1 - args.teacher) * put(ends['y']) + args.teacher * known)
                aux, _ = aux_loss(torch, heads, AUX, net.norm(h[n:, -1]), put(ends['margin']),
                                  put(ends['rank'], np.int64), torch.ones(len(v) - n, device=args.device))
                lv = lv + aux
            opt.zero_grad()
            (lp + args.value_weight * lv).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                run_p, run_v, seen = run_p + lp.item(), run_v + lv.item(), seen + 1
            if step % 500 == 0:
                print(f'{epoch} {step}/{total} ce {run_p / seen:.4f} v {run_v / seen:.4f} '
                      f'{step / (time.time() - t0):.1f} steps/s', flush=True)
                run_p = run_v = seen = 0.
        decisions.check('decisions of')
        if epoch == args.epochs - 1:
            log['value_coverage'] = ends_used.check('end-of-turn rows of')
        row = {'epoch': epoch, 'step': step, 'seconds': round(time.time() - t0),
               **evaluate(torch, np, net, val, value, known_loss, args.device)}
        log['epochs'].append(row)
        print(json.dumps(row), flush=True)
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'epoch': epoch}, args.run / 'net.pt')
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'epoch': epoch},
                   args.run / f'epoch-{epoch}.pt')
        (args.run / 'log.json').write_text(json.dumps(log, indent=1))


if __name__ == '__main__':
    main()
