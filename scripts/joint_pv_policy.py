"""Train a policy at scale beside an untouched served value net, plain (P) or weighted by outcome (W); and export it.

P copies the search's final moves. W is the same run, same batches in the same order, with each decision's loss scaled by
how well things went after the move played there:

* the served value net gives P(win) at each of a seat's own decisions, the game's result closes the sequence;
* the advantage is the generalized advantage estimate over those decisions (``LAMBDA`` 0.95 a decision, a horizon of
  about 20 decisions or four own turns): mostly what changed soon after the move, not the whole game's luck;
* each advantage is judged within its group: table lineup x turn group x phase (``GROUPS``; a group under ``MIN_ROWS``
  is pooled over lineups, then over turns). z = (advantage - group mean) / group standard deviation;
* weight = exp(z) clipped to ``CLIP``, divided by its group's mean. So every group keeps the total weight it has in P,
  and W differs from P only in which moves of a group count more. Without this the served value's own errors would
  set the weights: it never saw setup (it says 0.60 where 0.25 is right), and it reads high at three-GoodSettler
  tables. A decision whose label was relabelled weighs 1: the outcome belongs to the move played, not to the label.
  Setup decisions weigh 1 as in P: the served net's setup values are out of range (its rows start after setup).

``LAMBDA``, ``CLIP`` and the grouping were fixed before any W network was trained or played.

    joint_pv_policy.py weigh  --data A B --served checkpoints/value-c02v --out ADV
    joint_pv_policy.py group  --data A B --weights ADV
    joint_pv_policy.py train  --data A B VAL --val test --served checkpoints/value-c02v --arch S --run RUN [--weights ADV]
    joint_pv_policy.py export --run RUN --name NAME
    joint_pv_policy.py gain   --data HELD --weights HELD_ADV --declaration D --run RUN   (the rest comes from RUN's receipt)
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
TURNS = (10, 25, 40, 60)   # turn groups: below 10, 10-24, 25-39, 40-59, 60 and later (value_decision_gate's)
MIN_ROWS = 1000
GROUPS = 'lineup x turn group x phase, setup neutral, v2'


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


def group_ids(np, lineup, turn, phase):
    """Group codes from fine to coarse: lineup x turn x phase, turn x phase, phase."""
    turns = np.searchsorted(TURNS, turn, 'right')
    phase = phase.astype(np.int64)
    return [phase + 10 * turns + 100 * (1 + lineup.astype(np.int64)), phase + 10 * turns, phase + 1000]


def grouping(np, parts):
    """{group code: [rows, mean, sd, mean clipped weight]} over ``parts``: a function giving an iterator of (advantage,
    same, group ids). Two passes: moments first, then the mean weight under them. Only played (not relabelled) rows."""
    sums = {}
    for adv, same, ids in parts():
        for level in ids:
            codes, at = np.unique(level[same], return_inverse=True)
            a = adv[same].astype(np.float64)
            for c, n, s, q in zip(codes.tolist(), np.bincount(at), np.bincount(at, a), np.bincount(at, a * a)):
                t = sums.setdefault(c, [0, 0., 0., 0.])
                t[0], t[1], t[2] = t[0] + int(n), t[1] + float(s), t[2] + float(q)
    table = {c: [n, s / n, max(q / n - (s / n) ** 2, 1e-12) ** .5, 0.] for c, (n, s, q, _) in sums.items()}
    for adv, same, ids in parts():
        for level in ids:
            codes, at = np.unique(level[same], return_inverse=True)
            raw = raw_weight(np, adv[same], np.array([table[c][1:3] for c in codes.tolist()]).reshape(-1, 2)[at])
            for c, s in zip(codes.tolist(), np.bincount(at, raw)):
                table[c][3] += float(s) / table[c][0]
    return table


def raw_weight(np, adv, moments):
    return np.clip(np.exp((adv.astype(np.float64) - moments[:, 0]) / moments[:, 1]), *CLIP)


def weight(np, adv, same, ids, table):
    """Per-row weights: mean 1 in every group; 1 for relabelled rows."""
    out = np.ones(len(adv))
    todo = same.copy()
    for k, level in enumerate(ids):
        codes, at = np.unique(level, return_inverse=True)
        rows = np.array([table.get(c, [0, 0., 1., 1.]) for c in codes.tolist()])
        use = todo & ((rows[at, 0] >= MIN_ROWS) | (k == len(ids) - 1)) & (rows[at, 0] > 0)
        out[use] = raw_weight(np, adv[use], rows[at[use], 1:3]) / rows[at[use], 3]
        todo &= ~use
    return out.astype(np.float32)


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


def side_rows(np, folder, path):
    """(advantage, weighted at all, group ids) of one part; relabelled and setup decisions are not weighted."""
    with np.load(folder / side_name(path)) as z:
        adv, same = z['adv'], z['same']
    with np.load(path) as z:
        ids = group_ids(np, z['lineup'], z['turn'], z['phase'])
        same = same & (z['phase'] >= jp.PHASES.index('roll'))
    return adv, same, ids


def proven(folder, served, files):
    """The advantage folder's seal, refused unless it was made from exactly these parts and this value net."""
    seal = json.loads((folder / 'DONE.json').read_text())
    if seal['served_sha256'] != train_sha(f'{served}.npz') or seal['lambda'] != LAMBDA:
        raise ValueError(f'{folder}: advantages of another value net or setting')
    if sorted(seal['parts']) != sorted(map(side_name, files)):
        raise ValueError(f'{folder}: made from other parts')
    for path in files:
        part = json.loads(path.with_suffix('.json').read_text())['output_sha256']
        if seal['parts'][side_name(path)] != [part, train_sha(folder / side_name(path))]:
            raise ValueError(f'{folder}: no matching advantages for {path}')
    return seal


def group(args):
    """Write the group table for finished advantages, and report how much weight variance is left between groups."""
    import numpy as np
    files = list(train.inventory(args.data))
    proven(args.weights, args.served, files)
    out = args.weights / 'GROUPS.json'
    if out.exists():
        raise SystemExit(f'{out} exists')
    table = grouping(np, lambda: (side_rows(np, args.weights, p) for p in files))
    cells, square, total, count = {}, 0., 0., 0
    for path in files:
        adv, same, ids = side_rows(np, args.weights, path)
        w = weight(np, adv, same, ids, table).astype(np.float64)
        square, total, count = square + (w ** 2).sum(), total + w.sum(), count + len(w)
        codes, at = np.unique(ids[0], return_inverse=True)
        for c, n, s in zip(codes.tolist(), np.bincount(at), np.bincount(at, w)):
            t = cells.setdefault(c, [0, 0.])
            t[0], t[1] = t[0] + int(n), t[1] + float(s)
    mean = total / count
    between = sum(n * (s / n - mean) ** 2 for n, s in cells.values()) / (square - count * mean ** 2)
    report = {'rows': count, 'groups': len(cells), 'mean': mean, 'sd': (square / count - mean ** 2) ** .5,
              'between_group_share': between, 'effective_share': total ** 2 / count / square}
    out.write_text(json.dumps({'grouping': GROUPS, 'clip': CLIP, 'min_rows': MIN_ROWS, 'report': report,
                               'done_sha256': train_sha(args.weights / 'DONE.json'),
                               'table': {str(k): v for k, v in sorted(table.items())}}, indent=1))
    print(json.dumps(report))


def weighted(np, folder, served, files):
    """``load(path)`` that adds W's weights from proven advantages and their group table."""
    seal = proven(folder, served, files)
    groups = json.loads((folder / 'GROUPS.json').read_text())
    if (groups['grouping'], tuple(groups['clip']), groups['min_rows'], groups['done_sha256']) != (
            GROUPS, CLIP, MIN_ROWS, train_sha(folder / 'DONE.json')):
        raise ValueError(f'{folder}: a group table of other advantages or settings')
    table = {int(k): v for k, v in groups['table'].items()}

    def load(path):
        out = train.load_part(np, path)
        out['weight'] = weight(np, *side_rows(np, folder, path), table)
        return out
    return load, {'lambda': seal['lambda'], 'rows': seal['rows'], **{k: v for k, v in groups.items() if k != 'table'}}


def run(args):
    import numpy as np
    import torch
    rows = train.inventory(args.data)
    val = [p for p in rows if p.name.startswith(args.val)]
    files = [p for p in rows if p not in val]
    if args.lr_head is None:
        args.lr_head = 1e-3 * (128 / jp.HEAD_SHAPES.get(args.arch, (0, 128))[1]) ** .5
    origin = {}
    if args.init:   # a self-play round: exactly the declared training games, from exactly the declared policy
        from joint_pv_selfplay import declared, pinned
        config = json.loads(args.declaration.read_text())
        declared(np, config, 'train', files)
        if args.init != pinned(config['learner']) or not args.weights:
            raise ValueError('a round trains on from the declared learner, with outcome weights')
        origin = {'init_sha256': jp.artifact_sha256(args.init), 'declaration_sha256': train_sha(args.declaration),
                  'groups_sha256': train_sha(args.weights / 'GROUPS.json')}
    load, weights = weighted(np, args.weights, args.served, files) if args.weights else (None, None)
    args.run.mkdir(parents=True)

    def save(net, step):
        tmp = args.run / 'latest.tmp'
        torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}, 'step': step}, tmp)
        tmp.rename(args.run / 'latest.pt')
    start = started(torch, args.init, args.arch, args.served) if args.init else None
    net, info = heads.fit(torch, np, args.arch, args.served, files, [rows[p] for p in files], args, load, save, start)
    held = heads.score(torch, np, net, val, args.device)
    torch.save({'state': {k: v.cpu() for k, v in net.state_dict().items()}}, args.run / 'net.pt')
    log = {'args': {k: str(v) for k, v in vars(args).items() if k != 'do'}, 'arch': args.arch, 'served': args.served,
           'served_sha256': train_sha(f'{args.served}.npz'), 'weights': weights,
           'decisions_per_epoch': sum(rows[p] for p in files), **info, 'held_out': heads.summary(np, held), **origin,
           'net_sha256': train_sha(args.run / 'net.pt'),
           'data_sha256': data_sha(json.loads(p.with_suffix('.json').read_text())['output_sha256'] for p in files)}
    (args.run / 'log.json').write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1), flush=True)


def data_sha(digests):
    """One digest for a set of data parts, from the parts' own."""
    return hashlib.sha256(json.dumps(sorted(digests)).encode()).hexdigest()


def trained_round(np, run, declaration, held):
    """(training log, group table) of a finished round, refused unless its receipt names everything the held-out check
    relies on: this declaration, its learner, the network, the training parts and the group table. ``held`` must be
    exactly the declared held-out games, none of them trained on."""
    from joint_pv_selfplay import declared, pinned
    log, config = json.loads((run / 'log.json').read_text()), json.loads(declaration.read_text())
    folder = Path(log['args']['weights'])
    stem = pinned(config['learner'])
    now = {'net_sha256': train_sha(run / 'net.pt'), 'declaration_sha256': train_sha(declaration),
           'init_sha256': jp.artifact_sha256(stem), 'served_sha256': train_sha(f'{log["served"]}.npz'),
           'groups_sha256': train_sha(folder / 'GROUPS.json')}
    parts = [part for part, _ in json.loads((folder / 'DONE.json').read_text())['parts'].values()]
    now['data_sha256'] = data_sha(parts)
    differ = sorted(k for k, v in now.items() if log.get(k) != v)
    if differ or log['args']['init'] != stem:
        raise ValueError(f'{run}: its receipt names other {differ or ["init"]}')
    groups = json.loads((folder / 'GROUPS.json').read_text())
    if groups['done_sha256'] != train_sha(folder / 'DONE.json') or groups['grouping'] != GROUPS:
        raise ValueError(f'{folder}: a group table of other advantages or settings')
    declared(np, config, 'held', held)
    if {json.loads(p.with_suffix('.json').read_text())['output_sha256'] for p in held} & set(parts):
        raise ValueError('a held-out part was trained on')
    return log, {int(k): v for k, v in groups['table'].items()}


def started(torch, stem, arch, served):
    """The state of an exported policy to train on from, refused unless it has this shape beside this value net."""
    _, state, meta = jp._read(str(stem))
    if (meta['arch'], meta['served_sha256']) != (arch, train_sha(f'{served}.npz')):
        raise ValueError(f'{stem}: another shape, or trained beside another value net')
    return {k: torch.from_numpy(v.copy()) for k, v in state.items()}


def gain(args):
    """Did a self-play round improve on games it never saw? The training objective on held-out
    decisions, weight x (log probability after - before) of the move played, clustered by game. Copying alone cannot
    raise it: with every weight 1 it is minus the distance from the starting policy."""
    import numpy as np
    import torch
    files = list(train.inventory(args.data))
    log, table = trained_round(np, args.run, args.declaration, files)
    arch, served = log['arch'], log['served']
    proven(args.weights, served, files)
    before = heads.make_arm(torch, arch, served)
    before.load_state_dict(started(torch, log['args']['init'], arch, served))
    after = heads.make_arm(torch, arch, served)
    after.load_state_dict(torch.load(args.run / 'net.pt', map_location='cpu', weights_only=True)['state'])
    rows = {k: [] for k in ('weighted', 'plain', 'game', 'phase')}
    nets = [n.to(args.device).eval() for n in (before, after)]
    for path in files:
        d = train.load_part(np, path)
        with np.load(path) as z:
            rows['game'].append(z['game'])
        rows['phase'].append(d['phase'])
        w, step = weight(np, *side_rows(np, args.weights, path), table), []
        with torch.inference_mode():
            for s in range(0, len(w), 2048):
                sl = slice(s, s + 2048)
                x = torch.from_numpy(d['x'][sl].astype(np.float32)).to(args.device)
                legal = train.unpack(torch, np, d['legal'][sl], args.device)
                label = torch.from_numpy(d['label'][sl].astype(np.int64)).to(args.device)[:, None]
                a, b = (n(x)[0].masked_fill(~legal, -1e9).log_softmax(-1).gather(1, label)[:, 0] for n in nets)
                step.append((b - a).cpu().numpy())
        rows['plain'].append(np.concatenate(step))
        rows['weighted'].append(w * rows['plain'][-1])
    rows = {k: np.concatenate(v) for k, v in rows.items()}
    zero = dict.fromkeys(('weighted', 'plain'), np.zeros(len(rows['game'])))
    out = {'decisions': len(rows['game']), 'games': len(np.unique(rows['game'])),
           'weighted': heads.gap(np, rows, zero, 'weighted'), 'plain': heads.gap(np, rows, zero, 'plain'),
           'weighted_by_phase': {jp.PHASES[k]: heads.gap(np, rows, zero, 'weighted', k) for k in np.unique(rows['phase'])}}
    out['pass'] = out['weighted'][1] > 0
    (args.run / 'gain.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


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
    w, g, t, e, h = (sub.add_parser(k) for k in ('weigh', 'group', 'train', 'export', 'gain'))
    for p in (w, g, t, h):
        p.add_argument('--data', type=Path, nargs='+', required=True)
        if p is not h:
            p.add_argument('--served', required=True)
        p.add_argument('--device', default='mps')
    w.add_argument('--out', type=Path, required=True)
    t.add_argument('--val', required=True)
    t.add_argument('--arch', choices=['S', *jp.HEAD_SHAPES], required=True)
    t.add_argument('--run', type=Path, required=True)
    t.add_argument('--weights', type=Path)
    g.add_argument('--weights', type=Path, required=True)
    t.add_argument('--init', help='an exported policy to train on from (self-play)')
    t.add_argument('--declaration', type=Path, help='with --init: the self-play declaration the games were made for')
    for name in ('weights', 'declaration', 'run'):
        h.add_argument(f'--{name}', type=Path, required=True)
    for name, default in (('epochs', 2), ('batch', 1024), ('group', 6), ('seed', 28000)):
        t.add_argument(f'--{name}', type=int, default=default)
    t.add_argument('--lr-head', type=float, help='default 1e-3 x sqrt(128 / width), as scripts/joint_pv_size.py')
    t.add_argument('--lr-trunk', type=float, default=2e-4)
    e.add_argument('--run', type=Path, required=True)
    e.add_argument('--name', required=True)
    args = ap.parse_args(argv)
    if args.do == 'train' and bool(args.init) != bool(args.declaration):
        ap.error('--init and --declaration go together')
    if args.do == 'export':
        print(export(args.run, args.name))
        return SimpleNamespace()
    return {'weigh': weigh, 'group': group, 'train': run, 'gain': gain}[args.do](args)


if __name__ == '__main__':
    main()
