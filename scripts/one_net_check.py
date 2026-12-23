"""Is a new net good enough to take over from Release 23's two? The two offline limits, on test games no net trained on.

    ends     ends of turns, every seat: the new plan net against the plan net c02v
    inside   positions inside turns (``turn_rows``), our seats: the new turn net against the turn net c02m

One net is given as both. Each limit is on the extra log loss against the games' results at the upper one-sided 99% bound,
clustered by game, over all tables and, twice as wide because fewer games are played there, at GoodSettler tables: from
the spread between earlier nets, a net exactly as good as today's passes each limit about 50 to 90% of the time, and a
better one more often. Decided on unrounded numbers.

    one_net_check.py --plan checkpoints/value-c03n --turn checkpoints/value-c03n --batch BATCH --turns TURNS --out F.json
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
    for name in ('plan', 'turn', 'batch', 'turns', 'out'):
        ap.add_argument(f'--{name}', type=Path, required=True)
    ap.add_argument('--device', default='mps')
    args = ap.parse_args(argv)
    check_pair(PAIR[PLAN][0])

    def ends(path):
        with np.load(path) as z:
            d = {k: z[k] for k in ('x', 'ctx', 'y', 'game', 'lineup')}
        return extend_columns(d['x'], d['ctx']), d

    def inside(path):
        with np.load(path) as z:
            d = {k: z[k] for k in ('x', 'y', 'game', 'lineup')}
        return d['x'], d
    out = {'nets': {}}
    for name, stem, net, root, rows, limit in (('ends', args.plan, PLAN, args.batch, ends, ENDS_LIMIT),
                                               ('inside', args.turn, TURN, args.turns, inside, INSIDE_LIMIT)):
        (new, digest), (old, against) = (scorer(torch, s, args.device) for s in (stem, ROOT / PAIR[net][0]))
        out['nets'][name] = {'new': digest, 'against': against, 'data': hashlib.sha256(
            (root / 'DONE.json').read_bytes()).hexdigest()}
        out[name] = verdict(np, *compare(np, new, old, shards(root), rows), limit)
    out['pass'] = out['ends']['pass'] and out['inside']['pass']
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
