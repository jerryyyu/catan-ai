"""Are the moves a net changes better? Pair two nets on recorded search decisions and play out where they differ.

``pick``: rescore every contested decision of the recorded games with each net (``value_decision_gate``'s arithmetic)
and store the decisions whose first move differs for a named pair, with both plans.
``play``: rebuild the true position from the game's event log (``event_log_replay``), apply each plan, end the turn,
and continue both copies with the same bot until the deciding seat ends its ROUNDS-th own turn. Both copies get the same
deck and the same dice on every turn (``Draws``); a stolen card is drawn from its own stream. Every sampled decision
must end as SAMPLES pairs or a named exclusion, and a replay that breaks a rule stops the run.
``judge``: score those positions with judge nets (a finished game scores its real result) and report the mean gain of
B's pick over A's, with a game bootstrap. Offline research; hidden cards are used only to play the position out.
"""
import argparse
import collections
import gzip
import json
import multiprocessing
from pathlib import Path
import pickle
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / 'scripts', ROOT / 'src', ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
RUN = Path.home() / 'catan-rank' / 'runs' / 'value-data-r20-500k-mini'
ROUNDS = 2


def load_net(path, torch, dev):
    """A ``value_size`` checkpoint (.pt) or an exported v3 net (.npz), as f(standardized x) -> win logit."""
    import value_size as vs
    path = Path(path)
    if path.suffix == '.pt':
        import value_corner  # noqa: F401  (registers the corner sizes C and B)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        net = vs.make_net(torch, ck['size'])
        net.load_state_dict(ck['state'])
    else:
        z = np.load(path)
        net = vs.make_net(torch, 'S')
        net.net.load_state_dict({**{k[2:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('w:')},
                                 **{k: torch.from_numpy(z[k]) for k in ('tidx', 'pidx', 'gidx', 'types')}})
    return net.to(dev).eval()


def scorer(nets, std, dev):
    import torch
    z = np.load(std)
    mean, sd = (torch.from_numpy(z[k]).to(dev) for k in ('mean', 'sd'))
    loaded = {k: load_net(p, torch, dev) for k, p in nets.items()}

    def score(x, bs=2000):
        out = {k: [] for k in loaded}
        with torch.no_grad():
            for i in range(0, len(x), bs):
                b = (torch.from_numpy(np.asarray(x[i:i + bs], np.float32)).to(dev) - mean) / sd
                for k, n in loaded.items():
                    out[k].append(n(b)[0].float().cpu().numpy())
        return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}
    return score


def pick(args):
    import search_head as sh
    import value_decision_gate as vg
    from encoding_v3 import Context, extend
    nets = dict(n.split('=') for n in args.nets)
    pairs = [p.split(':') for p in args.pairs]
    score = scorer(nets, args.standardization, args.device)
    root = sh.SearchRoot(RUN)
    out, count, flips = [], 0, collections.Counter()
    types = {p: collections.Counter() for p in args.pairs}
    for key in root.shards('test'):
        if key[1] not in args.shards:
            continue
        arr = sh.read_search_shard(root, tuple(key), 'test', with_x=False, with_lines=True)
        raw = (RUN / 'search' / f'{key[1]}.npz').read_bytes()
        lines = collections.defaultdict(list)
        for line in arr['lines']:
            q = json.loads(line)
            if q.get('kind') == 'plan' and q.get('contested'):
                lines[q['game']].append(q)
        lo, block = int(arr['game'].min()), 50
        for g0 in range(lo, min(lo + args.games, int(arr['game'].max()) + 1), block):
            sel = np.flatnonzero((arr['game'] >= g0) & (arr['game'] < g0 + block))
            x = vg.stream_x(raw, sel)
            g, d, pl, wt = arr['game'][sel], arr['decision'][sel], arr['plan'][sel], arr['weight'][sel]
            k = (g.astype(np.int64) << 20) | d
            order = np.argsort(k, kind='stable')
            ks, recs, rows, at = k[order], [], [], 0
            for q in (q for game in range(g0, g0 + block) for q in lines[game]):
                kd = (q['game'] << 20) | q['decision']
                i = order[np.searchsorted(ks, kd):np.searchsorted(ks, kd, 'right')]
                base, i = i[pl[i] < 0], i[pl[i] >= 0]
                if not len(i) or not len(base):
                    continue
                ctx = Context(**{f: sh._tuples(v) for f, v in q['v3_context'].items()})
                rows.append(extend(x[i], ctx).astype(np.float32))
                recs.append((q, pl[i], wt[i], at, at + len(i), x[base[0]]))
                at += len(i)
            logits = score(np.concatenate(rows))
            for q, p_, w_, a, b, base in recs:
                spec, fm = vg.plan_specs(q, p_, w_), q['first_moves']
                best = {n: vg.argmax_first(vg.served_scores(q, spec, v[a:b])[1]) for n, v in logits.items()}
                count += 1
                for name, (m, n) in zip(args.pairs, pairs):
                    if best[m] is None or best[n] is None or fm[best[m]] == fm[best[n]]:
                        continue
                    flips[name] += 1
                    pa, pb = q['plans'][best[m]]['plan'], q['plans'][best[n]]['plan']
                    t = lambda z: z[0]['type'] if z else 'end_turn'  # noqa: E731
                    types[name][f'{t(pa)} -> {t(pb)}'] += 1
                    out.append({'pair': name, 'game': q['game'], 'turn': q['turn'], 'seat': q['seat'], 'a': pa, 'b': pb,
                                'shard': key[1], 'base': base})
            print(g0, count, dict(flips), flush=True)
    pickle.dump({'decisions': count, 'flips': dict(flips), 'types': {k: v.most_common(12) for k, v in types.items()},
                 'items': out}, open(args.out, 'wb'))


class Draws:
    """The engine's random source for one playout: dice depend only on (seed, turn), so two copies of a position roll
    the same numbers however many cards either one stole; steals have their own (seed, turn) stream."""

    def __init__(self, seed):
        self.seed, self.turn, self._at, self._dice, self._cards = seed, 0, None, None, None

    def _sync(self):
        if self._at != self.turn:
            self._at = self.turn
            self._dice = random.Random(f'dice:{self.seed}:{self.turn}')
            self._cards = random.Random(f'cards:{self.seed}:{self.turn}')

    def randint(self, a, b):
        self._sync()
        return self._dice.randint(a, b)

    def choice(self, seq):
        self._sync()
        return self._cards.choice(seq)


def own_state(s, p):
    from event_log_replay import DC
    return ([float(n) for n in s.hand[p]], sorted(s.sett[p]), sorted(s.city[p]), sorted(s.road[p]), s.rob,
            [sum(c == t for c, _ in s.dev[p]) for t in DC], s.kn[p])


def row_state(x, geo):
    x = np.asarray(x, np.float64)
    v = x[152:908].reshape(54, 14)
    return ([float(n) for n in np.rint(x[1206:1211] * 19)], np.flatnonzero(v[:, 0]).tolist(),
            np.flatnonzero(v[:, 1]).tolist(), sorted(geo.edges[i] for i in np.flatnonzero(x[908:1196].reshape(72, 4)[:, 0])),
            int(np.argmax(x[7:152:8])), [int(n) for n in np.rint(x[1304:1309])], int(np.rint(x[1196 + 7] * 14)))


_G = {}


def play_game(task):
    """Every sampled disagreement of one game: ([(item index, sample, side, result or None, final row or None)],
    [(item index, sample or None, reason)] for what could not be played)."""
    from catan_ai.bots import make_policy
    from catan_ai.card_planner import _fold
    from catan_ai.engine import Game, IllegalAction, Player, Resource
    from catan_ai.observation import Observation
    from tools.openhex.board import engine_board
    import event_log_replay as er
    text, items, samples, policy = task
    if 'geo' not in _G:
        _G['geo'] = er.Geo(Game.new(list('abcd'), 0).board)
    geo, res = _G['geo'], [Resource(r) for r in er.RES]
    rep = json.loads(text)
    board = engine_board(rep['board'])[0]
    s = er.Sim(rep, geo)
    want = collections.defaultdict(list)
    for i, it in items:
        want[(it['turn'], it['seat'])].append((i, it, row_state(it['base'], geo)))
    out, lost = [], []

    def start(seed, p):
        g = Game(board, [Player(c) for c in 'abcd'], Draws(seed), robber_tile=s.rob)
        for q, pl in enumerate(g.players):
            pl.resources = {r: s.hand[q][j] for j, r in enumerate(res)}
            pl.roads, pl.settlements, pl.cities = set(s.road[q]), set(s.sett[q]), set(s.city[q])
            pl.development, pl.knights = list(s.dev[q]), s.kn[q]
            pl.longest_road_award, pl.largest_army = s.lr == q, s.la == q
        deck = []
        for j, c in enumerate(er.DC):
            used = sum(x == c for d in s.dev for x, _ in d)
            used += sum(s.kn) if c == 'knight' else sum(s.pl[q][j - 2] for q in range(4)) if j > 1 else 0
            deck += [c] * (er.DECK[j] - used)
        random.Random(f'deck:{seed}').shuffle(deck)
        g.deck, g.turn, g.current, g.phase, g.setup_index = deck, s.turn, p, 'actions', 8
        g.rolled, g.longest_road_holder, g.largest_army_holder, g.played_development = 6, s.lr, s.la, s.playeddev
        return g

    def final_row(g, p, played, est):
        # The judge sees what the net saw in training: opponents' hands as estimated from public events (the estimate at
        # the decision, folded over the playout's events by the serving rule), never the true cards.
        for event in g.observed_view_events(p):
            _fold(est, event)
        t = er.Sim.__new__(er.Sim)
        t.geo, t.tile, t.port, t.rob, t.turn = geo, s.tile, s.port, g.robber_tile, g.turn
        t.hand = [[pl.resources[r] for r in res] for pl in g.players]
        t.sett, t.city = [set(pl.settlements) for pl in g.players], [set(pl.cities) for pl in g.players]
        t.road = [{tuple(sorted(e)) for e in pl.roads} for pl in g.players]
        t.dev, t.kn, t.pl = [list(pl.development) for pl in g.players], [pl.knights for pl in g.players], played
        t.lr, t.la, t.playeddev = g.longest_road_holder, g.largest_army_holder, g.played_development
        occ = [t.sett[q] | t.city[q] for q in range(4)]
        t.L = [er.lroad(geo, t.road[q], set().union(*[occ[k] for k in range(4) if k != q])) for q in range(4)]
        t.est = [[[h[r] for r in res] for h in est]] * 4
        return np.asarray(er.features(t, p), np.float16)

    def playout(plan, p, seed):
        g, played = start(seed, p), [list(q) for q in s.pl]
        est = [dict(zip(res, s.hand[q] if q == p else s.est[p][q])) for q in range(4)]
        bots = [make_policy(policy, seed + q) for q in range(4)]
        todo, ends = list(plan), 0
        while g.winner is None:
            c = g.current
            if todo:
                a = todo.pop(0)
                if a['type'] == 'steal' and g.phase != 'steal':
                    continue
                if a['type'] == 'move_robber' and g.phase != 'robber':
                    raise IllegalAction('plan out of step')
            elif ends == 0 and g.phase == 'actions' and c == p:
                a = {'type': 'end_turn'}
            else:
                a = bots[c].choose(Observation.for_policy(g, c, bots[c]), c)
            if a['type'] == 'end_turn' and c == p:
                if ends == ROUNDS:
                    return None, final_row(g, p, played, est)
                ends += 1
            if a['type'] == 'play_development' and a['card'] in er.DC[2:]:
                played[c][er.DC.index(a['card']) - 2] += 1
            g.rng.turn = g.turn
            g.apply(c, a)
            if ends and g.turn > s.turn + 60:
                raise IllegalAction('no end')
        return float(g.winner == p), None

    def settle(key):
        """Play the items of this turn whose recorded root equals the current position."""
        left = []
        for i, it, st in want.get(key, ()):
            if own_state(s, key[1]) != st:
                left.append((i, it, st))
                continue
            for k in range(samples):
                seed = it['game'] * 1000 + it['turn'] * 10 + k
                try:
                    pair = [(i, k, side, *playout(it[side], it['seat'], seed)) for side in ('a', 'b')]
                except IllegalAction as exc:
                    lost.append((i, k, f'illegal: {exc}'[:60]))
                    continue
                out.extend(pair)
        want[key] = left
    for ev in rep['events']:
        if s.nset == 8 and s.rolled is not None and not ev['type'].startswith(('resourcesProduced', 'resourceStolen')):
            settle((s.turn, s.seat[ev['player']] if ev['type'] == 'turnEnded' else s.turn % 4))
        s.ev(ev)
        if ev['type'] == 'turnEnded':
            s.endturn()
    if s.errs or s.winner is None:
        raise ValueError(f'game {rep["seed"]}: the replay broke a rule or has no winner: {s.errs[:3]}')
    lost += [(i, None, 'position not matched') for left in want.values() for i, *_ in left]
    return out, lost


def play(args):
    data = pickle.load(open(args.items, 'rb'))
    rng = random.Random(0)
    chosen = []
    for pair in sorted({it['pair'] for it in data['items']}):
        idx = [i for i, it in enumerate(data['items']) if it['pair'] == pair]
        chosen += sorted(rng.sample(idx, min(args.max_items, len(idx))))
    by = collections.defaultdict(list)
    for i in chosen:
        by[(data['items'][i]['shard'], data['items'][i]['game'])].append((i, data['items'][i]))

    def tasks():
        for shard in sorted({k[0] for k in by}):
            for line in gzip.open(RUN / f'{shard}.replays.jsonl.gz', 'rt'):
                seed = int(line.rsplit('"seed":', 1)[1].split(',')[0].strip(' }\n'))
                if (shard, seed) in by:
                    yield line, by[(shard, seed)], args.samples, args.policy
    idx, rows, res, lost = [], [], [], []
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
        for n, (out, bad) in enumerate(pool.imap_unordered(play_game, tasks())):
            lost += bad
            for i, k, side, r, row in out:
                idx.append((i, k, side == 'b'))
                res.append(np.nan if r is None else r)
                rows.append(np.zeros(1797, np.float16) if row is None else row)
            if n % 100 == 0:
                print(n, len(by), len(idx), len(lost), flush=True)
    idx = np.asarray(idx, np.int64).reshape(-1, 3)
    why = reconcile(chosen, args.samples, idx, lost)
    tmp = Path(f'{args.out}.tmp.npz')
    np.savez(tmp, idx=idx, res=np.asarray(res, np.float32), rows=np.asarray(rows), chosen=np.asarray(chosen),
             samples=args.samples, excluded=json.dumps(why))
    tmp.replace(args.out)
    print('done', len(chosen), 'items', len(idx), 'playouts', why)


def reconcile(chosen, samples, idx, lost):
    """{reason: sample pairs excluded}; raises unless every sampled pair was played on both sides or excluded once."""
    seen = collections.Counter()
    for i, k, side in np.asarray(idx).tolist():
        seen[(i, k, side)] += 1
    why, gone = collections.Counter(), collections.Counter()
    for i, k, reason in lost:
        for q in range(samples) if k is None else (k,):
            gone[(i, q)] += 1
            why[reason] += 1
    for i in chosen:
        for k in range(samples):
            state = (seen.pop((i, k, 0), 0), seen.pop((i, k, 1), 0), gone.pop((i, k), 0))
            if state not in ((1, 1, 0), (0, 0, 1)):
                raise ValueError(f'item {i} sample {k}: played (a, b) and excluded {state}')
    if seen or gone:
        raise ValueError('playouts for items that were not sampled')
    return dict(why)


def judge(args):
    data = pickle.load(open(args.items, 'rb'))
    z = np.load(args.playouts)
    idx, res, rows, why = z['idx'], z['res'], z['rows'], json.loads(str(z['excluded']))
    pairs = len(z['chosen']) * int(z['samples'])
    if sum(why.values()) > .02 * pairs:
        raise ValueError(f'{why} of {pairs} pairs excluded; more than 2% could bias the comparison')
    live = np.isnan(res)
    logits = scorer(dict(n.split('=') for n in args.nets), args.standardization, args.device)(rows[live])
    report = {'decisions': data['decisions'], 'flips': data['flips'], 'types': data['types'], 'excluded_pairs': why,
              'sampled_pairs': pairs, 'gain': {}}
    items = data['items']
    for name, l in logits.items():
        v = res.astype(np.float64).copy()
        v[live] = 1 / (1 + np.exp(-l))
        o = np.lexsort((idx[:, 2], idx[:, 1], idx[:, 0]))
        a, b = o[::2], o[1::2]
        if not ((idx[a, :2] == idx[b, :2]).all() and (idx[a, 2] == 0).all() and (idx[b, 2] == 1).all()):
            raise ValueError('unpaired playouts')
        d, it = v[b] - v[a], idx[a, 0]
        for pair in sorted({x['pair'] for x in items}):
            m = np.asarray([items[i]['pair'] == pair for i in it])
            u, inv = np.unique(it[m], return_inverse=True)
            mean = np.bincount(inv, d[m]) / np.bincount(inv)
            game = np.asarray([items[i]['game'] for i in u])
            gu, gi = np.unique(game, return_inverse=True)
            s, c = np.bincount(gi, mean), np.bincount(gi)
            rng = np.random.default_rng(0)
            w = np.stack([np.bincount(rng.integers(0, len(gu), len(gu)), minlength=len(gu)) for _ in range(2000)])
            bs = (w @ s) / (w @ c)
            report['gain'][f'{pair} | judge {name}'] = {
                'items': len(u), 'pairs': int(m.sum()), 'finished': float((~live[a[m]]).mean()),
                'mean_pp': 100 * float(mean.mean()), 'ci95_pp': [100 * float(q) for q in np.percentile(bs, [2.5, 97.5])],
                'one_sided_95_pp': 100 * float(np.percentile(bs, 5)),
                'per_game_pp': 100 * float(mean.mean()) * data['flips'][pair] / data['decisions']}
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('pick', 'play', 'judge'))
    p.add_argument('--nets', nargs='+', default=[], help='NAME=PATH')
    p.add_argument('--pairs', nargs='+', default=[], help='A:B')
    p.add_argument('--shards', nargs='+', default=['test-0000'])
    p.add_argument('--games', type=int, default=1000, help='games per shard')
    p.add_argument('--standardization')
    p.add_argument('--device', default='cpu')
    p.add_argument('--items')
    p.add_argument('--playouts')
    p.add_argument('--policy', default='planner_pv2_tiles')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--max-items', type=int, default=4000)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out')
    a = p.parse_args()
    {'pick': pick, 'play': play, 'judge': judge}[a.mode](a)
