"""Corner-token value nets for ``value_size`` (PR: should the value net read corners instead of tiles?).

``C``: 78 tokens. 54 corners (pieces, port, open / buildable flags, road distances and the corner's three roads with
their owners and buildable flags), 19 tiles (resource, pips, robber), 4 players, 1 global. ``B``: the same plus one
learned attention boost per layer, head and board relation (corner-corner neighbour, corner-tile, tile-corner,
tile-tile neighbour), starting at zero. Both read exactly the 1,797 columns the tile net reads.

Every ``value_size`` mode works with sizes C and B through this file:

    value_corner.py train --dir WORK --name c16 --rows 16000000 --nets C:0.0014 B:0.0014 --standardization C02V.npz
    value_corner.py score --dir WORK --name c16 --standardization C02V.npz
    value_corner.py contested --dir WORK            # the contested flags of every test row, from inputs alone
    value_corner.py compare --dir WORK --name c16 --against a16      # C and B against S and M; one run may hold all four
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import value_size as vs  # noqa: E402

SHAPE = {'d': 128, 'heads': 4, 'mlp': 256, 'layers': 4}
RELATIONS = 4
_base = vs.make_net


def layout():
    """(corner [54][35], tile [19][8], relation [78, 78]) flat column indices; column 1797 is a constant zero (a
    coastal corner has two roads). A corner's roads are listed counterclockwise by angle, so one of the 12
    symmetries maps every token onto another token's columns up to a turn of the three road slots."""
    import encoding_v3 as e
    from catan_ai.engine import Game
    b = Game.new(list('abcd'), 0).board
    edges = [tuple(sorted(x)) for x in b.edges]
    roads = [[] for _ in range(54)]
    for i, (u, v) in enumerate(edges):
        for a, c in ((u, v), (v, u)):
            (x0, y0), (x1, y1) = b.vertices[a], b.vertices[c]
            roads[a].append((round(math.atan2(y1 - y0, x1 - x0) % (2 * math.pi), 6), i))
    corner = []
    for v in range(54):
        row = list(range(e.V0 + 14 * v, e.V0 + 14 * v + 14)) + list(range(e.XV0 + 6 * v, e.XV0 + 6 * v + 6))
        ids = [i for _, i in sorted(roads[v])]
        for i in ids:
            row += [*range(e.E0 + 4 * i, e.E0 + 4 * i + 4), e.XE0 + i]
        corner.append(row + [e.WIDTH] * (5 * (3 - len(ids))))
    tile = [list(range(8 * t, 8 * t + 8)) for t in range(19)]
    rel = np.zeros((78, 78), np.int64)                              # 0: no boost
    for u, v in edges:
        rel[u, v] = rel[v, u] = 1
    sets = [set(t.vertices) for t in b.tiles]
    for t, s in enumerate(sets):
        for v in s:
            rel[v, 54 + t], rel[54 + t, v] = 2, 3
        for k, o in enumerate(sets):
            if len(s & o) == 2:
                rel[54 + t, 54 + k] = 4
    return corner, tile, rel


def make_net(torch, size, drop=vs.DROP):
    if size not in 'CB':
        return _base(torch, size, drop)
    import encoding_v3 as e
    F, nn = torch.nn.functional, torch.nn
    corner, tile, rel = layout()
    _, players, glob = e.token_index()
    d, heads = SHAPE['d'], SHAPE['heads']

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.linear1, self.linear2 = nn.Linear(d, SHAPE['mlp']), nn.Linear(SHAPE['mlp'], d)
            nn.init.xavier_uniform_(self.qkv.weight)                # nn.MultiheadAttention's initialization, as S
            nn.init.zeros_(self.qkv.bias)
            nn.init.zeros_(self.out.bias)

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            for name, idx in (('cidx', corner), ('tidx', tile), ('pidx', players), ('gidx', glob), ('rel', rel)):
                self.register_buffer(name, torch.as_tensor(np.asarray(idx), dtype=torch.long))
            self.register_buffer('types', torch.tensor([0] * 54 + [1] * 19 + [2] * 4 + [3]))
            self.corner, self.tile = nn.Linear(35, d), nn.Linear(8, d)
            self.player, self.glob = nn.Linear(len(players[0]), d), nn.Linear(len(glob), d)
            self.pos = nn.Parameter(torch.randn(78, d) * .02)
            self.kind = nn.Parameter(torch.randn(4, d) * .02)
            self.layers = nn.ModuleList(Layer() for _ in range(SHAPE['layers']))
            self.boost = nn.Parameter(torch.zeros(SHAPE['layers'], heads, RELATIONS)) if size == 'B' else None
            self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.margin, self.rank = Trunk(), nn.Linear(d, 1), nn.Linear(d, 4)

        def forward(self, x):
            n, p, b = self.net, drop if self.training else 0., len(x)
            x = F.pad(x, (0, 1))
            h = torch.cat([n.corner(x[:, n.cidx]), n.tile(x[:, n.tidx]), n.player(x[:, n.pidx]),
                           n.glob(x[:, n.gidx]).unsqueeze(1)], 1) + n.pos + n.kind[n.types]
            for i, l in enumerate(n.layers):
                last = i == len(n.layers) - 1                       # the heads read the global token only
                q, k, v = l.qkv(l.norm1(h)).chunk(3, -1)
                q = q[:, -1:] if last else q
                mask = None
                if n.boost is not None and not last:                # the global token has no board relation
                    mask = F.pad(n.boost[i], (1, 0))[:, n.rel]
                q, k, v = (a.view(b, -1, heads, d // heads).transpose(1, 2) for a in (q, k, v))
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p).transpose(1, 2).reshape(b, -1, d)
                h = (h[:, -1:] if last else h) + F.dropout(l.out(o), p)
                h = h + F.dropout(l.linear2(F.dropout(F.relu(l.linear1(l.norm2(h))), p)), p)
            r = n.norm(h[:, -1])
            return n.head(r)[:, 0], self.margin(r)[:, 0], self.rank(r)
    return Net()


def contested_flags(x):
    """(expansion, longest road) per v3 row: an open corner of 8+ pips within two roads of us and of an opponent; our
    longest road and the best opponent's within one, the longer at least 4."""
    import encoding_v3 as e
    from catan_ai.engine import Game
    tiles = Game.new(list('abcd'), 0).board.tiles
    x = np.asarray(x, np.float32)
    pips = np.rint(x[:, 6:152:8] * 5)
    total = np.zeros((len(x), 54))
    for t, tile in enumerate(tiles):
        total[:, list(tile.vertices)] += pips[:, [t]]
    v = x[:, e.XV0:e.XE0].reshape(-1, 54, 6)
    hops = np.rint(v[:, :, 2:] * 5)
    spot = (v[:, :, 0] > 0) & (total >= 8) & (hops[:, :, 0] <= 2) & (hops[:, :, 1:].min(2) <= 2)
    road = np.rint(x[:, e.P0 + 4 + 27 * np.arange(4)] * 15)
    best = road[:, 1:].max(1)
    return spot.any(1), (np.abs(road[:, 0] - best) <= 1) & (np.maximum(road[:, 0], best) >= 4)


def contested(args):
    order = json.loads((Path(args.dir) / 'order.json').read_text())
    ic = vs.int_columns()
    out, digest = [], hashlib.sha256()
    for r in order['test']:
        d = vs.load_shard(vs.shard_path(args, *r))
        vs.add_rows(digest, r, [d[2], *d[5:9]])
        x = np.empty((len(d[2]), 1797), np.float16)
        x[:, ic], x[:, ~ic] = d[0], d[1]
        out.append(np.stack(contested_flags(x), 1))
    flags = np.concatenate(out)
    tmp = Path(args.dir) / 'contested.tmp.npz'
    np.savez(tmp, expansion=flags[:, 0], road=flags[:, 1], rows=digest.hexdigest())
    os.replace(tmp, Path(args.dir) / 'contested.npz')
    print(json.dumps({'rows': len(flags), 'expansion': float(flags[:, 0].mean()), 'road': float(flags[:, 1].mean()),
                      'either': float(flags.any(1).mean())}))


def scored(args, name):
    """A run's scores, refused unless they came from the nets now in its folder over this row order."""
    out = Path(args.dir) / 'runs' / name
    return vs.bound(args, out / 'scores.npz', {p.name: vs.sha(p) for p in out.glob('*.pt') if p.stem != 'state'})


def compare(args):
    """Log-loss gains (positive: the first net is better) of the corner nets over the size run's S and M and of B over
    C, and of the size run's M and L over S, on every declared cut; and the loss parts of the declared bar."""
    a, ma = scored(args, args.against)
    b, mb = scored(args, args.name)
    c = np.load(Path(args.dir) / 'contested.npz')
    if not ma['rows'] == mb['rows'] == str(c['rows']) or not all(np.array_equal(a[k], b[k]) for k in vs.LABELS):
        raise SystemExit('the two runs and the contested flags do not cover the same rows in the same order')
    y, game, turn = a['y'].astype(np.float64), a['game'], a['turn']
    if not len(y) == len(c['road']) == len(c['expansion']):
        raise SystemExit('contested flags of another length')
    loss = {}
    for z, sizes in ((a, 'SML'), (b, 'CB')):
        for size in sizes:
            got = [k for k in z.files if k.startswith(f'net:{size}_')]
            if size == 'L' and not got:                             # L is context, not part of the bar
                continue
            if len(got) != 1:
                raise SystemExit(f'expected one {size} net, found {got}')
            v = z[got[0]].astype(np.float64)
            if not np.isfinite(v).all():
                raise SystemExit(f'{got[0]} has a score that is not finite')
            loss[size] = np.logaddexp(0, v) - y * v
    gs = a['lineup'] == 1
    cuts = {'all': np.ones(len(y), bool), 'gs3': gs, 'gs3 our seat': gs & (a['bot'] == 0),
            'contested': c['expansion'] | c['road'], 'contested expansion': c['expansion'], 'contested road': c['road'],
            'not contested': ~(c['expansion'] | c['road']),
            **{f'turn {lo}-{hi if hi < 10 ** 6 else ""}': (turn >= lo) & (turn < hi) for lo, hi in vs.PHASES}}
    cuts = {k: m for k, m in cuts.items() if m.any()}
    gain = {f'{p} over {q}': {k: vs.boot((loss[q] - loss[p])[m], game[m]) for k, m in cuts.items()}
            for p, q in ('CS', 'BS', 'CM', 'BM', 'BC', 'MS', 'LS') if p in loss}
    best = min('CB', key=lambda k: loss[k].mean())
    g, hot = gain[f'{best} over S']['all'], gain[f'{best} over S'].get('contested')
    bar = {'better corner net': best,
           'value 1: at least 0.0020 overall': g['gain'] >= .0020 and g['lcb99'] > 0,
           'value 2: beats M': bool(loss[best].mean() < loss['M'].mean()),
           'policy 1: at least 0.0010 overall': g['gain'] >= .0010 and g['lcb99'] > 0,
           'policy 2: at least 0.0015 on contested': bool(hot and hot['gain'] >= .0015 and hot['lcb99'] > 0)}
    rep = {'loss': {k: {n: float(v[m].mean()) for n, m in cuts.items()} for k, v in loss.items()},
           'share': {k: float(m.mean()) for k, m in cuts.items()}, 'gain': gain, 'bar': bar}
    vs.write_json(Path(args.dir) / 'runs' / args.name / 'compare.json', rep)
    print(json.dumps({'bar': bar, **{k: {n: round(q['gain'], 5) for n, q in v.items()} for k, v in gain.items()}}, indent=1))


vs.make_net = make_net
vs.SIZES.update(C=SHAPE, B=SHAPE)

if __name__ == '__main__':
    vs.main({'contested': contested, 'compare': compare})
