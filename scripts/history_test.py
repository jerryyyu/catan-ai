"""Offline test: what does public game history add to the value net and to the policy?

Test A: hand-made summary numbers (``history_rows.summarize``). Two arms in lockstep on the same rows, batches and starting weights:

    H   the reader sees the row's own game (completed turns before the row's turn)
    X   the same network reads another game's history at the same turn: the control for extra weights and training

``value`` trains only the reader on top of the frozen served net, on game results of end-of-turn rows, and scores held-out
games: log loss of H, X and the served net, by table and turn group, and again after giving every net its own best offset
per table type and turn group (what is left is more than knowing who is playing). ``flips`` replays recorded search
decisions: how often each arm changes the first move the served net picks. ``policy`` trains the H2 head from scratch on
search moves with either history.

    python scripts/history_test.py value  --roots R... --history HDIR... --served S --run RUN
    python scripts/history_test.py flips  --served S --run RUN --root R --history HDIR --shard test-0000 --out F.json
    python scripts/history_test.py policy --data A --val VAL --history HDIR... --served S --run RUN
"""
from __future__ import annotations

import argparse
import gzip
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

import history_net as hn  # noqa: E402
import history_rows as hr  # noqa: E402
import joint_pv as jp  # noqa: E402
import joint_pv_heads as heads  # noqa: E402
import joint_pv_train as train  # noqa: E402

ARMS = ('H', 'X')
TURNS = (10, 25, 40, 60)
TABLES = ('self', 'gs3', 'mix_2v2')
CONTROL_SEED = 91


def shard_store(np, pairs, partial=False):
    """One split's history from ``pairs`` of (producer shard, history folder): exactly the games those shards hold, from
    caches made of the replays sealed beside them."""
    caches, games = [], []
    for shard, folder in pairs:
        cache = folder / f'{shard.stem}.npz'
        sealed = json.loads((shard.parent / 'DONE.json').read_text())['shard_files_sha256'][shard.stem]['replays.jsonl.gz']
        with np.load(cache) as z:
            if (hr.cache_identity(z) or (None, None))[1] != sealed:
                raise ValueError(f'{cache}: not made from the replays of {shard}')
        with np.load(shard) as z:
            games.append(np.unique(z['game']))
        caches.append(cache)
    return hr.Store(caches, np.concatenate(games), partial)


def part_store(np, parts, folders, partial=False):
    """The same for policy parts: each receipt names the replays its games came from."""
    made, games = {}, []
    for f in folders:
        for cache in sorted(f.glob('*.npz')):
            if '.tmp' not in cache.name:
                with np.load(cache) as z:
                    made[(hr.cache_identity(z) or (None, None))[1]] = cache
    wanted = [json.loads(p.with_suffix('.json').read_text())['source']['replays.jsonl.gz'] for p in parts]
    if set(wanted) - made.keys():
        raise ValueError(f'{len(set(wanted) - made.keys())} replay files have no history')
    for p in parts:
        with np.load(p) as z:
            games.append(np.unique(z['game']))
    return hr.Store([made[w] for w in sorted(set(wanted))], np.concatenate(games), partial)


def apart(train_store, held_store):
    """Refuse two splits that share a game: a control may only borrow history from its own split."""
    if train_store.at.keys() & held_store.at.keys():
        raise ValueError('training and held-out games overlap')
    return train_store, held_store


def pair(store, game, turn, seat):
    """{arm: [n, 4, N_SUMMARY]} for the same decisions."""
    return {'H': hr.summarize(*store.batch(game, turn, seat)),
            'X': hr.summarize(*store.batch(*store.strangers(game, turn, CONTROL_SEED), seat))}


def schedule(step, total, base):
    return base * max(min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(step / total, 1))), .01)


# ------------------------------------------------------------------------------------------------ value
def value_part(np, path):
    """One producer shard's end-of-turn rows with what the report needs: result, game, turn, seat, table, ours."""
    d = train.load_value(np, path)
    with np.load(path) as z:
        d.update(turn=z['turn'].astype(np.int64), seat=z['seat'].astype(np.int64), table=z['lineup'].astype(np.int64))
    seats = {}
    with gzip.open(path.with_suffix('').with_suffix('.games.jsonl.gz'), 'rt') as f:
        for line in f:
            g = json.loads(line)
            seats[g['seed']] = [s == 'ours' for s in g['seats']]
    d['ours'] = np.array([seats[int(g)][s] for g, s in zip(d['game'], d['seat'])])
    return d


def value_stream(np, files, store, batch, seed, out, stop):
    try:
        rng = np.random.default_rng(seed)
        for i in rng.permutation(len(files)):
            d = value_part(np, files[i])
            order = rng.permutation(len(d['y']))
            for s in range(0, len(order), batch):
                if stop.is_set():
                    return
                k = np.sort(order[s:s + batch])
                out.put((d['x'][k], d['y'][k], pair(store, d['game'][k], d['turn'][k], d['seat'][k])))
        out.put(None)
    except BaseException as exc:  # noqa: BLE001 (re-raised by the consumer)
        out.put(exc)


def score_value(torch, np, nets, served, files, store, device, batch):
    """Per held-out row: result, groups, and the logit of every net."""
    out = {k: [] for k in ('y', 'game', 'turn', 'table', 'ours', 'served', *nets)}
    with torch.inference_mode():
        for path in files:
            d = value_part(np, path)
            for k in ('y', 'game', 'turn', 'table', 'ours'):
                out[k].append(d[k])
            for s in range(0, len(d['y']), batch):
                sl = slice(s, s + batch)
                x = torch.from_numpy(d['x'][sl].astype(np.float32)).to(device)
                out['served'].append(served.value(served.tokens(x)).cpu().numpy())
                histories = pair(store, d['game'][sl], d['turn'][sl], d['seat'][sl])
                for a, net in nets.items():
                    out[a].append(net(x, torch.from_numpy(histories[a]).to(device)).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def log_loss(np, logit, y):
    return np.logaddexp(0, logit.astype(np.float64)) - y * logit.astype(np.float64)


def centred(np, logit, y, group):
    """``logit`` with the offset per group that fits its results best (Newton): removes 'who is playing and when'."""
    out = logit.astype(np.float64).copy()
    for g in np.unique(group):
        m, b = group == g, 0.
        for _ in range(25):
            p = 1 / (1 + np.exp(-(out[m] + b)))
            b += (y[m] - p).sum() / max((p * (1 - p)).sum(), 1e-9)
        out[m] += b
    return out


def by_game(np, diff, game):
    """[mean, one-sided 99% bounds low and high] of a per-row difference, clustered by game."""
    _, at = np.unique(game, return_inverse=True)
    total, size = np.bincount(at, diff), np.bincount(at)
    mean, n = total.sum() / size.sum(), len(size)
    if n < 2:
        return [float(mean), None, None]
    se = float(np.sqrt(((total - mean * size) ** 2).sum() * n / (n - 1)) / size.sum())
    return [round(float(v), 6) for v in (mean, mean - 2.3263 * se, mean + 2.3263 * se)]


def value_report(np, r):
    group = r['table'] * 10 + np.searchsorted(TURNS, r['turn'], 'right')
    loss = {k: log_loss(np, r[k], r['y']) for k in ('served', *ARMS)}
    flat = {k: log_loss(np, centred(np, r[k], r['y'], group), r['y']) for k in ('served', *ARMS)}
    cuts = {'all': np.ones(len(r['y']), bool), 'gs3, our seat': (r['table'] == 1) & r['ours'], 'gs3': r['table'] == 1,
            'self': r['table'] == 0, 'mix_2v2': r['table'] == 2,
            **{f'turn group {k}': np.searchsorted(TURNS, r['turn'], 'right') == k for k in range(len(TURNS) + 1)}}
    out = {}
    for name, m in cuts.items():
        if not m.any():
            continue
        out[name] = {'rows': int(m.sum()), 'games': len(np.unique(r['game'][m])), 'won': float(r['y'][m].mean()),
                     'loss': {k: float(v[m].mean()) for k, v in loss.items()},
                     'mean_probability': {k: float((1 / (1 + np.exp(-r[k][m].astype(np.float64)))).mean()) for k in loss},
                     'H_minus_X': by_game(np, (loss['H'] - loss['X'])[m], r['game'][m]),
                     'H_minus_served': by_game(np, (loss['H'] - loss['served'])[m], r['game'][m]),
                     'X_minus_served': by_game(np, (loss['X'] - loss['served'])[m], r['game'][m]),
                     'H_minus_X_centred': by_game(np, (flat['H'] - flat['X'])[m], r['game'][m])}
    return out


def value(args):
    import numpy as np
    import torch
    torch.manual_seed(args.seed)
    args.run.mkdir(parents=True)
    if len(args.roots) != len(args.history):
        raise ValueError('one history folder per root, in the same order')
    pick = lambda split, n: [(p, h) for r, h in zip(args.roots, args.history)  # noqa: E731
                             for p in sorted(r.glob(f'{split}-*.npz'))[:n]]
    train_pairs, held_pairs = pick('train', args.train_shards), pick('test', args.test_shards)
    files, held = [p for p, _ in train_pairs], [p for p, _ in held_pairs]
    store, held_store = apart(shard_store(np, train_pairs, args.partial_history),
                              shard_store(np, held_pairs, args.partial_history))
    nets = {a: hn.make_value(torch, args.served).to(args.device).train() for a in ARMS}
    nets['X'].load_state_dict(nets['H'].state_dict())
    before = {k: v.cpu().clone() for k, v in nets['H'].trunk.state_dict().items()}
    opts = {a: torch.optim.AdamW(n.history.parameters(), lr=args.lr, weight_decay=.01) for a, n in nets.items()}
    rows = sum(json.loads(p.with_suffix('.json').read_text())['rows'] for p in files)
    total, step, t0 = max(1, rows // args.batch), 0, time.time()
    q, stop = queue.Queue(2), threading.Event()
    threading.Thread(target=value_stream, daemon=True, args=(
        np, files, store, args.batch, args.seed, q, stop)).start()
    seen = 0
    for x, y, histories in train.batches(q):
        x, y = torch.from_numpy(x.astype(np.float32)).to(args.device), torch.from_numpy(y.astype(np.float32)).to(args.device)
        for a, net in nets.items():
            opts[a].param_groups[0]['lr'] = schedule(step, total, args.lr)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x, torch.from_numpy(histories[a]).to(args.device)), y)
            opts[a].zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.history.parameters(), 1.)
            opts[a].step()
        step, seen = step + 1, seen + len(y)
        if step % 200 == 0:
            print(f'{step}/{total} {seen / (time.time() - t0):.0f} rows/s', flush=True)
    if seen != rows:
        raise RuntimeError(f'{seen} rows were trained on, the receipts say {rows}')
    if any(not torch.equal(before[k], v.cpu()) for n in nets.values() for k, v in n.trunk.state_dict().items()):
        raise RuntimeError('the served value net changed')
    for a, net in nets.items():
        torch.save({k: v.cpu() for k, v in net.history.state_dict().items()}, args.run / f'value-{a}.pt')
        net.eval()
    served = jp.make_net(torch, args.served).to(args.device).eval()
    r = score_value(torch, np, nets, served, held, held_store, args.device, args.score_batch)
    out = {'args': {k: str(v) for k, v in vars(args).items()}, 'train_rows': rows, 'seconds': round(time.time() - t0),
           'reader_parameters': sum(p.numel() for p in nets['H'].history.parameters()), 'report': value_report(np, r)}
    (args.run / 'value.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['report']['all'], indent=1))


# ------------------------------------------------------------------------------------------------ changed moves
def flips(args):
    """First moves of recorded, contested search picks under the served net and under each arm: every afterstate of a
    decision shares that decision's history shift, exactly as a seat would play it."""
    import numpy as np
    import torch
    import search_head as sh
    import value_decision_gate as gate
    from encoding_v3 import Context, extend
    from tiles_value_v3 import TilesValueNetV3
    base = TilesValueNetV3(str(Path(args.served).resolve()), dtype=args.dtype)
    store = shard_store(np, [(args.root / f'{args.shard}.npz', args.history)], args.partial_history)
    arms = {}
    for a in ARMS:
        arms[a] = hn.make_reader(torch)
        arms[a].load_state_dict(torch.load(args.run / f'value-{a}.pt', weights_only=True))
        arms[a].eval()
    root = sh.SearchRoot(args.root)
    key = next(k for k in root.shards(args.shard.split('-')[0]) if k[1] == args.shard)
    arrays, raw, lineup, _ = gate._shard(str(args.root), key, args.shard.split('-')[0])
    games = np.unique(arrays['game'])[:args.games]
    sel = np.flatnonzero(np.isin(arrays['game'], games) & (arrays['plan'] >= 0))
    x = gate.stream_x(raw, sel)
    code = (arrays['game'][sel].astype(np.int64) << 20) | arrays['decision'][sel].astype(np.int64)
    order = np.argsort(code, kind='stable')
    codes, wanted, out = code[order], set(games.tolist()), {a: [] for a in ARMS}
    for line in arrays['lines']:
        rec = json.loads(line)
        if rec.get('kind') != 'plan' or not rec.get('contested') or rec['game'] not in wanted:
            continue
        k = (rec['game'] << 20) | rec['decision']
        idx = order[np.searchsorted(codes, k):np.searchsorted(codes, k, 'right')]
        if not len(idx):
            continue
        v3 = extend(x[idx], Context(**{f: sh._tuples(v) for f, v in rec['v3_context'].items()}))
        plain = np.asarray(base.logits(v3), np.float64)
        histories = pair(store, [rec['game']], [rec['turn']], [rec['seat']])
        for a in ARMS:
            with torch.inference_mode():
                shift = arms[a](torch.from_numpy(histories[a]))[0].numpy()
            new = np.asarray(hn.shift_served(base, shift).logits(v3), np.float64)
            row = dict(zip(gate.FIELDS, gate.decision_row(rec, arrays['plan'][sel][idx], arrays['weight'][sel][idx], plain,
                                                          new, lineup[rec['game']])))
            out[a].append((rec['game'], row['fm_a'] != row['fm_b'], lineup[rec['game']], row['type_a'], row['type_b']))
    report = {'decisions': len(out['H']), 'games': len(games)}
    end = gate.TYPES.index('end_turn')
    for a, rows in out.items():
        g, f, t, ta, tb = map(np.asarray, zip(*rows))
        report[a] = {'flip_rate': by_game(np, f.astype(float), g),
                     'by_table': {TABLES[k]: float(f[t == k].mean()) for k in np.unique(t) if k < 3},
                     'by_served_first_move': {gate.TYPES[k]: {'picks': int((ta == k).sum()), 'changed': float(f[ta == k].mean())}
                                              for k in np.unique(ta)},
                     'end_turn_share': [float((ta == end).mean()), float((tb == end).mean())]}
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ------------------------------------------------------------------------------------------------ policy
MOVES = ((jp.ROLL, 'roll'), (jp.END, 'end turn'), (jp.BUY, 'buy development'), (jp.KNIGHT, 'knight'),
         (jp.ROADS2, 'road building'), (jp.MONO, 'monopoly'), (jp.YOP, 'year of plenty'), (jp.BANK, 'bank trade'),
         (jp.DISCARD, 'discard'), (jp.ACCEPT, 'trade reply'), (jp.OFFER, 'offer'), (jp.STEAL, 'steal'),
         (jp.ROBBER, 'robber'), (jp.SETTLE, 'settlement'), (jp.CITY, 'city'), (jp.ROAD, 'road'))


def move_type(np, label):
    """Index into ``MOVES`` of each recorded move."""
    return np.searchsorted([first for first, _ in MOVES], label, 'right') - 1


def policy(args):
    import numpy as np
    import torch
    torch.manual_seed(args.seed)
    args.run.mkdir(parents=True, exist_ok=True)
    rows = train.inventory([args.data, args.val])
    val = [p for p in rows if p.parent == args.val]
    files = [p for p in rows if p.parent == args.data][:args.parts]
    counts = [rows[p] for p in files]
    store, held_store = apart(part_store(np, files, args.history, args.partial_history),
                              part_store(np, val, args.history, args.partial_history))
    nets = {a: hn.make_policy(torch, args.served).to(args.device).train() for a in ARMS}
    nets['X'].load_state_dict(nets['H'].state_dict())
    params = {a: [p for p in n.parameters() if p.requires_grad] for a, n in nets.items()}
    opts = {a: torch.optim.AdamW(p, lr=args.lr, weight_decay=.01) for a, p in params.items()}

    def load(path):
        d = train.load_part(np, path)
        with np.load(path) as z:
            d.update(game=z['game'], turn=z['turn'].astype(np.int64), seat=z['seat'].astype(np.int64))
        return d
    plans = [train.plan(np, counts, args.group, args.batch, args.seed + e) for e in range(args.epochs)]
    total, step, t0 = sum(len(s) for _, s in plans), 0, time.time()
    for epoch, (order, sizes) in enumerate(plans):
        used, q, stop = train.Ledger(np, files, counts), queue.Queue(2), threading.Event()
        threading.Thread(target=train.produce, daemon=True, args=(np, files, order, sizes, used.start, [], {}, 0, load,
                                                                  args.group, args.seed + epoch, q, stop)).start()
        for d, _ in train.batches(q):
            used.mark(d['at'])
            x = torch.from_numpy(d['x'].astype(np.float32)).to(args.device)
            legal, label = train.unpack(torch, np, d['legal'], args.device), torch.from_numpy(
                d['label'].astype(np.int64)).to(args.device)
            weight = torch.from_numpy(d['weight']).to(args.device)
            histories = pair(store, d['game'], d['turn'], d['seat'])
            for a, net in nets.items():
                opts[a].param_groups[0]['lr'] = schedule(step, total, args.lr)
                p = net(x, torch.from_numpy(histories[a]).to(args.device))[0].masked_fill(~legal, -1e9)
                loss = train.policy_loss(torch, p, label, weight)
                opts[a].zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params[a], 1.)
                opts[a].step()
            step += 1
            if step % 500 == 0:
                print(f'{step}/{total} {time.time() - t0:.0f} s', flush=True)
        used.check('decisions of')
    scored = {}
    for a, net in nets.items():
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, args.run / f'policy-{a}.pt')
        scored[a] = score_policy(torch, np, net.eval(), a, val, load, held_store, args.device, args.score_batch)
    H, X = scored['H'], scored['X']
    kinds = move_type(np, H['label'])
    gap = lambda key, phase=None: heads.gap(np, H, X, key, phase)  # noqa: E731
    out = {'args': {k: str(v) for k, v in vars(args).items()}, 'decisions': sum(counts), 'seconds': round(time.time() - t0),
           **{a: heads.summary(np, r) for a, r in scored.items()}, 'H_minus_X': {'ce': gap('ce'), 'top1': gap('hit')},
           'H_minus_X_ce_by_phase': {jp.PHASES[k]: gap('ce', k) for k in np.unique(H['phase'])},
           'H_minus_X_ce_by_move': {MOVES[k][1]: {'n': int((kinds == k).sum()), 'ce': heads.gap(
               np, {**H, 'phase': kinds}, X, 'ce', k)} for k in np.unique(kinds) if len(np.unique(H['game'][kinds == k])) > 1},
           'changed_moves': float((H['pick'] != X['pick']).mean())}
    (args.run / 'policy.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('H_minus_X', 'changed_moves', 'seconds')}, indent=1))


def score_policy(torch, np, net, arm, files, load, store, device, batch):
    out = {k: [] for k in ('hit', 'ce', 'phase', 'game', 'pick', 'label')}
    with torch.inference_mode():
        for path in files:
            d = load(path)
            out['phase'].append(d['phase'])
            out['game'].append(d['game'])
            out['label'].append(d['label'])
            for s in range(0, len(d['label']), batch):
                sl = slice(s, s + batch)
                history = pair(store, d['game'][sl], d['turn'][sl], d['seat'][sl])[arm]
                p = net(torch.from_numpy(d['x'][sl].astype(np.float32)).to(device), torch.from_numpy(history).to(device))[0]
                p = p.masked_fill(~train.unpack(torch, np, d['legal'][sl], device), -1e9).log_softmax(-1).cpu().numpy()
                lab, best = d['label'][sl], p.argmax(1)
                out['pick'].append(best)
                out['hit'].append(best == lab)
                out['ce'].append(-p[np.arange(len(lab)), lab])
    return {k: np.concatenate(v) for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='do', required=True)
    v, f, p = (sub.add_parser(k) for k in ('value', 'flips', 'policy'))
    for q in (v, f, p):
        q.add_argument('--served', required=True)
        q.add_argument('--run', type=Path, required=True)
        q.add_argument('--partial-history', action='store_true', help='smoke runs: accept caches made with --games')
    for q in (v, p):
        q.add_argument('--history', type=Path, nargs='+', required=True)
        q.add_argument('--lr', type=float, default=1e-3)
        q.add_argument('--seed', type=int, default=28000)
        q.add_argument('--device', required=True)
        q.add_argument('--score-batch', type=int, default=2048, help='held-out rows scored at once (memory only)')
    v.add_argument('--roots', type=Path, nargs='+', required=True)
    v.add_argument('--train-shards', type=int, default=None, help='first N training shards of each root')
    v.add_argument('--test-shards', type=int, default=None)
    v.add_argument('--batch', type=int, default=2048)
    f.add_argument('--root', type=Path, required=True)
    f.add_argument('--history', type=Path, required=True)
    f.add_argument('--shard', default='test-0000')
    f.add_argument('--games', type=int, default=1000)
    f.add_argument('--dtype', default='float32')
    f.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--val', type=Path, required=True)
    p.add_argument('--parts', type=int, default=None)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--group', type=int, default=6)
    args = ap.parse_args(argv)
    {'value': value, 'flips': flips, 'policy': policy}[args.do](args)


if __name__ == '__main__':
    main()
