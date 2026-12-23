"""Is a new net good enough to take over from Release 23's two? The offline limits, on test games no net trained on.

    ends      ends of turns, every seat: the new plan net against the plan net c02v
    inside    positions inside turns (``turn_rows``), our seats: the new turn net against the turn net c02m
    playouts  ends of turns inside playouts (``playout_ends``): the new plan net, which judges them in look-ahead, against c02v
    openings  only for a net that is to replace the placement net P1 (``--openings``). (a) Positions after a settlement
              (``opening_rows``), every seat: at most ``OPENING_LIMIT`` more log loss than P1. (b) 4,000 settlement choices of older
              games with 16 spots each, every spot played out 8 times (placement-data-v1, in no net's training): the spot the net
              likes best wins at most ``PICK_LIMIT`` less often than P1's.

One net is given as both. The first three limits are on the extra log loss against the results at the upper one-sided 99% bound,
clustered by game, over all tables and, twice as wide because fewer games are played there, at GoodSettler tables: from
the spread between earlier nets, a net exactly as good as today's passes each limit about 50 to 90% of the time, and a
better one more often. Decided on unrounded numbers.

    one_net_check.py --plan checkpoints/value-c03n --turn checkpoints/value-c03n --batch BATCH --turns TURNS --playouts F.npz --out F.json
    ... --openings OPENINGS --placements placement-data-v1        for c03o as well
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ENDS_LIMIT, INSIDE_LIMIT = 0.0003, 0.0005
PLAYOUT_LIMIT = 0.0006     # a twelfth of the rows of ``ends``
OPENING_LIMIT, PICK_LIMIT = 0.0002, 0.010
PLACEMENTS_SHA256 = 'b53112a0dc3e5530d602095d265b47cfd723bb0d879ff001df29e8e060cb823e'      # its 500 game files, one after another
GS_FACTOR = 2        # GoodSettler tables get twice the limit
SURE = 2.3263        # one-sided 99%
GS_TABLE = 1         # lineup code of one seat of ours against three GoodSettlers


def interval(np, d, game, z=SURE):
    """[mean, low, high] of ``d``, clustered by game. Never rounded."""
    _, at = np.unique(game, return_inverse=True)
    total, size = np.bincount(at, d), np.bincount(at)
    mean, n = total.sum() / size.sum(), len(size)
    se = np.sqrt(((total - mean * size) ** 2).sum() * n / (n - 1)) / size.sum()
    return [float(mean), float(mean - z * se), float(mean + z * se)]


def scorer(torch, stem, device):
    """rows [n, 1797] -> logits of a served export, refused unless its bytes are the ones its metadata names."""
    import numpy as np
    from tiles_v3 import make_net_v3
    raw = Path(f'{stem}.npz').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if json.loads(Path(f'{stem}.meta.json').read_text())['npz_sha256'] != digest:
        raise ValueError(f'{stem}: weights differ from their metadata')
    with np.load(f'{stem}.npz') as z:
        state = {k[2:] if k.startswith('w:') else k: torch.from_numpy(z[k].copy()) for k in z.files
                 if k.startswith('w:') or k in ('tidx', 'pidx', 'gidx', 'types')}
        mean, sd = z['mean'].astype(np.float32), z['sd'].astype(np.float32)
    net = make_net_v3(torch)
    net.load_state_dict(state)
    net = net.to(device).eval()
    dead = sd < 1e-3

    def score(x, batch=4096):
        if (np.abs(x[:, dead] - mean[dead]) > 1e-3).any():
            raise ValueError(f'{stem} is asked about rows it never saw the like of')
        out = []
        with torch.inference_mode():
            for s in range(0, len(x), batch):
                v = (x[s:s + batch].astype(np.float32) - mean) / sd
                out.append(net(torch.from_numpy(v).to(device)).cpu().numpy())
        return np.concatenate(out).astype(np.float64)
    return score, digest


def shards(root):
    """The root's sealed test shards, each checked against its seal."""
    done = json.loads((root / 'DONE.json').read_text())
    for stem, digest in sorted(done['shards'].items()):
        if stem.startswith('test-'):
            path = root / f'{stem}.npz'
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'{path} differs from its seal')
            yield path


def compare(np, new, old, paths, rows):
    """Per row of the test shards: extra log loss of ``new`` over ``old``, its game and its table."""
    change, game, table = [], [], []
    for path in paths:
        x, d = rows(path)
        a, b = new(x), old(x)
        change.append(np.logaddexp(0, a) - np.logaddexp(0, b) - d['y'] * (a - b))
        game.append(d['game'])
        table.append(d['lineup'])
    return tuple(map(np.concatenate, (change, game, table)))


def settled(np, path):
    """(rows, columns) of one shard's positions after a settlement."""
    with np.load(path) as z:
        d = {k: z[k][z['moment'] == 0] for k in ('x', 'y', 'game', 'lineup')}
    return d['x'], d


def p1():
    """rows (encoder v3 or v2) -> P1's logits, and the digest of its weights; the pinned export only."""
    import numpy as np
    from catan_ai.value_arms_serving import PLACEMENT_ARMS, _load_pinned
    from encoding_v3 import V2_WIDTH
    net = _load_pinned('p1', PLACEMENT_ARMS, 'p1')
    return (lambda x: np.concatenate([np.asarray(net.logits(x[i:i + 1024, :V2_WIDTH].astype(np.float64)), np.float64)
                                      for i in range(0, len(x), 1024)])), net.meta['npz_sha256']


def placements(np, folder):
    """(rows [4000 x 16, 1324], share of playouts won [4000, 16], game [4000]) of the played-out settlement choices."""
    files = sorted((folder / 'games').glob('*.json'))
    digest = hashlib.sha256()
    x, won, game = [], [], []
    for f in files:
        raw = f.read_bytes()
        digest.update(raw)
        for d in json.loads(raw)['decisions']:
            x.append(np.array([c['x'] for c in d['candidates']], np.float32))
            won.append([c['wins'] / c['playouts'] for c in d['candidates']])
            game.append(int(f.stem))
    if digest.hexdigest() != PLACEMENTS_SHA256:
        raise ValueError(f'{folder}: not the pinned placement data')
    return np.concatenate(x), np.array(won), np.array(game)


def picks(np, new, old, won, game):
    """How much more often the new net's favourite spot wins than the old one's: scores and ``won`` [choices, spots]."""
    at = np.arange(len(won))
    gain = won[at, new.argmax(1)] - won[at, old.argmax(1)]
    out = interval(np, gain, game)
    return {'gain': out, 'wins': float(won[at, new.argmax(1)].mean()), 'against': float(won[at, old.argmax(1)].mean()),
            'any spot': float(won.mean()), 'choices': len(won), 'limit': -PICK_LIMIT, 'pass': out[1] >= -PICK_LIMIT}


def as_opened(np, x, moment=None):
    """v2 rows of a settlement just placed, as the seat asks the net about them (``net_placement``), or marked otherwise."""
    from encoding_v3 import Context, extend
    from turn_phase import OPEN, pose
    nothing = Context(((0, 0, 0),) * 4, 'actions', True, False, 0, None, None, (0,) * 5)
    return pose(np.concatenate([extend(x[i:i + 4096], nothing).astype(np.float16) for i in range(0, len(x), 4096)]), OPEN if moment is None else moment)


def verdict(np, change, game, table, limit):
    gs = table == GS_TABLE
    out = {'all': interval(np, change, game), 'GoodSettler tables': interval(np, change[gs], game[gs])}
    limits = {'all': limit, 'GoodSettler tables': GS_FACTOR * limit}
    return {**out, 'rows': len(change), 'games': len(np.unique(game)), 'limits': limits,
            'pass': all(out[k][2] <= v for k, v in limits.items())}


def main(argv=None):
    import numpy as np
    import torch
    from two_nets import PAIR, PLAN, TURN, check_pair
    from vpto_perf_v3_columns import extend_columns
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('plan', 'turn', 'batch', 'turns', 'playouts', 'out'):
        ap.add_argument(f'--{name}', type=Path, required=True)
    ap.add_argument('--openings', type=Path, help='the sealed opening rows: the net is also to replace P1')
    ap.add_argument('--placements', type=Path, help='with --openings: placement-data-v1')
    ap.add_argument('--device', default='mps')
    args = ap.parse_args(argv)
    if bool(args.openings) != bool(args.placements):
        ap.error('--openings and --placements go together')
    check_pair(PAIR[PLAN][0])

    def ends(path):
        with np.load(path) as z:
            d = {k: z[k] for k in ('x', 'ctx', 'y', 'game', 'lineup')}
        return extend_columns(d['x'], d['ctx']), d

    def plain(path):
        with np.load(path) as z:
            d = {k: z[k] for k in ('x', 'y', 'game', 'lineup')}
        return d['x'], d

    def file_sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    out = {'nets': {}}
    for name, stem, net, paths, seal, rows, limit in (
            ('ends', args.plan, PLAN, shards(args.batch), args.batch / 'DONE.json', ends, ENDS_LIMIT),
            ('inside', args.turn, TURN, shards(args.turns), args.turns / 'DONE.json', plain, INSIDE_LIMIT),
            ('playouts', args.plan, PLAN, [args.playouts], args.playouts, plain, PLAYOUT_LIMIT)):
        (new, digest), (old, against) = (scorer(torch, s, args.device) for s in (stem, ROOT / PAIR[net][0]))
        out['nets'][name] = {'new': digest, 'against': against, 'data': file_sha(seal)}
        out[name] = verdict(np, *compare(np, new, old, paths, rows), limit)
    out['pass'] = all(out[k]['pass'] for k in ('ends', 'inside', 'playouts'))
    if args.openings:
        (new, digest), (old, against) = scorer(torch, args.plan, args.device), p1()
        change, game, _ = compare(np, new, old, shards(args.openings), lambda path: settled(np, path))
        loss = interval(np, change, game)
        x, won, of = placements(np, args.placements)
        ranked = picks(np, new(as_opened(np, x)).reshape(won.shape), old(x).reshape(won.shape), won, of)
        out['nets']['openings'] = {'new': digest, 'against': against, 'data': file_sha(args.openings / 'DONE.json')}
        out['openings'] = {'log loss': {'all': loss, 'rows': len(change), 'limit': OPENING_LIMIT, 'pass': loss[2] <= OPENING_LIMIT},
                           'picks': ranked}
        out['replaces P1'] = out['pass'] and out['openings']['log loss']['pass'] and ranked['pass']
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
