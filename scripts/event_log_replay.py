"""Independent Catan replay from the OpenHex event log only (no catan_ai engine, no training code for the state).
Board index order (tile/vertex/edge numbering) is read off the engine's Board geometry by xy position."""

import math
import collections

S3 = math.sqrt(3)
RES = ["brick", "lumber", "wool", "grain", "ore"]  # encoder order (documented)
OH = {"wood": "lumber", "brick": "brick", "sheep": "wool", "wheat": "grain", "ore": "ore"}
TER = {
    "forest": "lumber",
    "hills": "brick",
    "pasture": "wool",
    "fields": "grain",
    "mountains": "ore",
    "desert": "desert",
}
DEV = {
    "knight": "knight",
    "victoryPoint": "victory_point",
    "roadBuilding": "road_building",
    "yearOfPlenty": "year_of_plenty",
    "monopoly": "monopoly",
}
DC = ["victory_point", "knight", "monopoly", "year_of_plenty", "road_building"]
DECK = [5, 14, 2, 2, 2]
RI = {r: i for i, r in enumerate(RES)}


def cu(p):
    return (p["x"], p["y"], p["z"])


def hx(h):
    return (S3 * (h[0] + h[1] / 2), 1.5 * h[1])


def corners(h):
    x, y, z = h
    return [(x + 1, y, z + 1), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)]


class Geo:
    def __init__(s, board):  # engine Board for numbering only
        k = lambda p: (round(p[0], 2) + 0.0, round(p[1], 2) + 0.0)
        hexes = [(q, r, -q - r) for q in range(-2, 3) for r in range(-2, 3) if abs(q + r) <= 2]
        # vertex position = mean of hex centres adjusted: use unit offsets of the 6 corners
        vpos = {}
        for h in hexes:
            cx, cy = hx(h)
            for v in corners(h):
                vpos.setdefault(v, []).append((cx, cy))
        # a corner is the mean of the three hex centres around it (off-board hexes included)
        full = {}
        big = [(q, r, -q - r) for q in range(-4, 5) for r in range(-4, 5)]
        for h in big:
            for v in corners(h):
                full.setdefault(v, []).append(hx(h))
        ve = {k(p): i for i, p in enumerate(board.vertices)}
        s.v = {v: ve[k((sum(p[0] for p in full[v]) / 3, sum(p[1] for p in full[v]) / 3))] for v in vpos}
        te = {
            k(
                (sum(board.vertices[v][0] for v in t.vertices) / 6, sum(board.vertices[v][1] for v in t.vertices) / 6)
            ): i
            for i, t in enumerate(board.tiles)
        }
        s.t = {h: te[k(hx(h))] for h in hexes}
        s.tv = {s.t[h]: [s.v[c] for c in corners(h)] for h in hexes}
        s.edges = [tuple(sorted(e)) for e in board.edges]
        s.ei = {e: i for i, e in enumerate(s.edges)}
        s.nb = [set() for _ in range(54)]
        for a, b in s.edges:
            s.nb[a].add(b)
            s.nb[b].add(a)
        s.vt = [[] for _ in range(54)]
        for t, vs in s.tv.items():
            for v in vs:
                s.vt[v].append(t)


class G:
    pass


def lroad(geo, roads, blocked):
    adj = collections.defaultdict(list)
    for e in roads:
        adj[e[0]].append(e)
        adj[e[1]].append(e)
    best = 0

    def go(v, used, n):
        nonlocal best
        best = max(best, n)
        if n and v in blocked:
            return
        for e in adj[v]:
            if e not in used:
                go(e[0] + e[1] - v, used | {e}, n + 1)

    for v in list(adj):
        go(v, frozenset(), 0)
    return best


class Sim:
    def __init__(s, rep, geo):
        s.geo = geo
        s.rep = rep
        s.seat = {c: i for i, c in enumerate(rep["turnOrder"])}
        b = rep["board"]
        s.tile = {}
        for t in b["tiles"]:
            s.tile[geo.t[cu(t["location"])]] = (TER[t["terrain"]], t.get("number"))
        s.port = {}
        for p in b["ports"]:
            for v in p["vertices"]:
                s.port[geo.v[cu(v)]] = OH[p["resource"]] if p.get("resource") else "any"
        s.rob = geo.t[cu(b["robber"])]
        s.hand = [[0] * 5 for _ in range(4)]
        s.sett = [set() for _ in range(4)]
        s.city = [set() for _ in range(4)]
        s.road = [set() for _ in range(4)]
        s.dev = [[] for _ in range(4)]
        s.kn = [0] * 4
        s.pl = [[0, 0, 0] for _ in range(4)]
        s.turn = 0
        s.playeddev = False
        s.lr = None
        s.la = None
        s.winner = None
        s.nset = 0
        s.rolled = None
        s.errs = []
        s.est = [
            [[0.0] * 5 for _ in range(4)] for _ in range(4)
        ]  # est[viewer][player] : documented rule, hidden discards
        s.estp = [[[0.0] * 5 for _ in range(4)] for _ in range(4)]  # the same with discards public (OpenHex rule)
        s.trades = [0] * 4

    def rate(s, p, r):
        ks = {s.port.get(v) for v in s.sett[p] | s.city[p]}
        return 2 if RES[r] in ks else 3 if "any" in ks else 4

    def pub(s, p):
        return len(s.sett[p]) + 2 * len(s.city[p]) + 2 * (s.lr == p) + 2 * (s.la == p)

    def vp(s, p):
        return s.pub(p) + sum(c == "victory_point" for c, _ in s.dev[p])

    def move(s, d, vis=None, discard=False, src=None, thief=None):
        """d: per-player delta lists. vis: viewers who see exact cards (None: all)."""
        for p in range(4):
            for r in range(5):
                s.hand[p][r] += d[p][r]
                if s.hand[p][r] < 0:
                    s.errs.append("neg hand")
        for est, pubd in ((s.est, False), (s.estp, True)):
            for w in range(4):
                E = est[w]
                if vis is None or w in vis or (discard and pubd):
                    for p in range(4):
                        for r in range(5):
                            E[p][r] += d[p][r]
                else:
                    tot = sum(E[src])
                    if tot:
                        for r in range(5):
                            a = E[src][r] / tot
                            E[src][r] -= a
                            if thief is not None:
                                E[thief][r] += a
                for p in range(4):
                    c = sum(s.hand[p])
                    for r in range(5):
                        E[p][r] = max(0.0, E[p][r])
                    t = sum(E[p])
                    for r in range(5):
                        E[p][r] = E[p][r] * c / t if t else c / 5

    def z(s):
        return [[0] * 5 for _ in range(4)]

    def pay(s, p, cost):
        d = s.z()
        for r, n in cost.items():
            d[p][RI[r]] -= n
        s.move(d)

    def roads_upd(s):
        occ = [s.sett[p] | s.city[p] for p in range(4)]
        L = [lroad(s.geo, s.road[p], set().union(*[occ[q] for q in range(4) if q != p])) for p in range(4)]
        s.L = L
        m = max(L)
        if s.lr is not None and L[s.lr] >= 5 and L[s.lr] == m:
            return
        top = [p for p in range(4) if L[p] == m]
        s.lr = top[0] if m >= 5 and len(top) == 1 else None

    def ev(s, e):
        k = e["type"]
        p = s.seat[e["player"]] if e.get("player") else None
        g = s.geo
        if k == "setupSettlementPlaced":
            v = g.v[cu(e["vertex"])]
            s.sett[p].add(v)
            s.nset += 1
            if s.nset > 4:
                d = s.z()
                for t in g.vt[v]:
                    if s.tile[t][0] != "desert":
                        d[p][RI[s.tile[t][0]]] += 1
                s.move(d)
            s.roads_upd()
        elif k in ("setupRoadPlaced", "roadBuilt", "freeRoadPlaced"):
            s.road[p].add(tuple(sorted(g.v[cu(v)] for v in e["vertices"])))
            if k == "roadBuilt":
                s.pay(p, {"brick": 1, "lumber": 1})
            s.roads_upd()
        elif k == "diceRolled":
            n = e["die1"] + e["die2"]
            s.rolled = n
            if n != 7:
                want = s.z()
                for t, (res, num) in s.tile.items():
                    if num == n and t != s.rob and res != "desert":
                        for v in g.tv[t]:
                            for q in range(4):
                                want[q][RI[res]] += (v in s.sett[q]) + 2 * (v in s.city[q])
                for r in range(5):
                    bank = 19 - sum(h[r] for h in s.hand)
                    a = [want[q][r] for q in range(4)]
                    if sum(a) > bank:
                        if sum(x > 0 for x in a) == 1:
                            q = [x > 0 for x in a].index(True)
                            a = [0] * 4
                            a[q] = bank
                        else:
                            a = [0] * 4
                    for q in range(4):
                        want[q][r] = a[q]
                s.lastprod = want
                s.move(want)
        elif k == "resourcesProduced":
            got = s.z()
            for c, m in e["production"].items():
                for r, n in m.items():
                    got[s.seat[c]][RI[OH[r]]] += n
            if got != s.lastprod:
                s.errs.append("production differs")
        elif k == "setupResourcesGranted":
            pass
        elif k == "resourcesDiscarded":
            for r, n in sorted(e["resources"].items()):
                for _ in range(n):
                    d = s.z()
                    d[p][RI[OH[r]]] -= 1
                    s.move(d, {p}, True, p)
        elif k == "robberMoved":
            s.rob = g.t[cu(e["location"])]
        elif k == "knightPlayed":
            s.rm(p, "knight")
            s.kn[p] += 1
            s.rob = g.t[cu(e["location"])]
            s.playeddev = True
            if s.kn[p] >= 3 and (s.la is None or s.kn[p] > s.kn[s.la]):
                s.la = p
        elif k == "resourceStolen":
            q = s.seat[e["target"]]
            d = s.z()
            r = RI[OH[e["resource"]]]
            d[q][r] -= 1
            d[p][r] += 1
            s.move(d, {p, q}, False, q, p)
        elif k == "turnEnded":
            pass
        elif k == "cityBuilt":
            v = g.v[cu(e["vertex"])]
            s.sett[p].remove(v)
            s.city[p].add(v)
            s.pay(p, {"grain": 2, "ore": 3})
        elif k == "settlementBuilt":
            v = g.v[cu(e["vertex"])]
            s.sett[p].add(v)
            s.pay(p, {"brick": 1, "lumber": 1, "wool": 1, "grain": 1})
            s.roads_upd()
        elif k == "devCardBought":
            s.dev[p].append((DEV[e["card"]], s.turn))
            s.pay(p, {"wool": 1, "grain": 1, "ore": 1})
        elif k == "roadBuildingPlayed":
            s.rm(p, "road_building")
            s.pl[p][2] += 1
            s.playeddev = True
        elif k == "yearOfPlentyPlayed":
            s.rm(p, "year_of_plenty")
            s.pl[p][1] += 1
            s.playeddev = True
            d = s.z()
            for r in e["resources"]:
                d[p][RI[OH[r]]] += 1
            s.move(d)
        elif k == "monopolyPlayed":
            s.rm(p, "monopoly")
            s.pl[p][0] += 1
            s.playeddev = True
            r = RI[OH[e["resource"]]]
            d = s.z()
            for q in range(4):
                if q != p:
                    d[q][r] -= s.hand[q][r]
                    d[p][r] += s.hand[q][r]
            s.move(d)
        elif k == "bankTradeExecuted":
            for r, n in e["offering"].items():
                if n % s.rate(p, RI[OH[r]]):
                    s.errs.append("bank rate")
            d = s.z()
            for r, n in e["offering"].items():
                d[p][RI[OH[r]]] -= n
            for r, n in e["requesting"].items():
                d[p][RI[OH[r]]] += n
            s.move(d)
        elif k == "tradeExecuted":
            q = s.seat[e["partner"]]
            d = s.z()
            for r, n in e["offering"].items():
                d[p][RI[OH[r]]] -= n
                d[q][RI[OH[r]]] += n
            for r, n in e["requesting"].items():
                d[p][RI[OH[r]]] += n
                d[q][RI[OH[r]]] -= n
            s.move(d)
            s.trades[p] += 1
            s.trades[q] += 1
        elif k in ("longestRoadAwarded", "largestArmyAwarded"):
            if (s.lr if "Road" in k else s.la) != p:
                s.errs.append(k)
        elif k == "gameWon":
            s.winner = p
        elif k.startswith("trade") or k in ("nothingToSteal", "longestRoadLost"):
            pass
        else:
            s.errs.append("unknown " + k)

    def rm(s, p, c):
        i = next(i for i, (x, t) in enumerate(s.dev[p]) if x == c and t < s.turn)
        s.dev[p].pop(i)

    def endturn(s):
        s.turn += 1
        s.playeddev = False
        s.rolled = None


def features(s, me):
    """The 1,797 documented encoder-v3 columns, recomputed from the independent state."""
    g = s.geo
    o = [0.0] * 1797
    seats = [(me + k) % 4 for k in range(4)]
    for t in range(19):
        res, num = s.tile[t]
        o[t * 8 + (RES + ["desert"]).index(res)] = 1.0
        o[t * 8 + 6] = (
            0 if num is None else {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}[num]
        ) / 5
        o[t * 8 + 7] = float(t == s.rob)
    for v in range(54):
        b = 152 + 14 * v
        for k, p in enumerate(seats):
            o[b + 2 * k] = float(v in s.sett[p])
            o[b + 2 * k + 1] = float(v in s.city[p])
        pt = s.port.get(v)
        if pt:
            o[b + 8 + (["any"] + RES).index(pt)] = 1.0
    for i, ed in enumerate(g.edges):
        for k, p in enumerate(seats):
            o[908 + 4 * i + k] = float(ed in s.road[p])
    own = [s.sett[p] | s.city[p] for p in range(4)]
    occ = set().union(*own)
    est = [s.hand[p] if p == me else s.est[me][p] for p in range(4)]
    openv = {v for v in range(54) if v not in occ and not (g.nb[v] & occ)}
    pips = lambda n: 6 - abs(7 - n)
    for k, p in enumerate(seats):
        b = 1196 + 27 * k
        f = [
            s.pub(p) / 10,
            len(s.sett[p]) / 5,
            len(s.city[p]) / 4,
            len(s.road[p]) / 15,
            s.L[p] / 15,
            float(s.lr == p),
            float(s.la == p),
            s.kn[p] / 14,
            len(s.dev[p]) / 25,
            sum(s.hand[p]) / 19,
        ]
        f += [x / 19 for x in est[p]]
        inc = [0] * 5
        for v in own[p]:
            for t in g.vt[v]:
                res, num = s.tile[t]
                if num and t != s.rob:
                    inc[RI[res]] += pips(num) * (2 if v in s.city[p] else 1)
        f += [x / 30 for x in inc]
        rt = [s.rate(p, r) for r in range(5)]
        f += [float(3 in rt)] + [float(x == 2) for x in rt]
        ends = {v for ed in s.road[p] for v in ed}
        f += [(0 if len(s.sett[p]) >= 5 else len(ends & openv)) / 10]
        o[b : b + 27] = f
        if k == 0:
            rates = rt
    cnt = [sum(c == x for c, _ in s.dev[me]) for x in DC]
    o[1304:1309] = [float(c) for c in cnt]
    o[1309:1314] = [r / 4 for r in rates]
    o[1314] = min(s.turn, 400) / 400
    o[1315 + me] = 1.0
    o[1319:1324] = [max(0.0, 19 - sum(est[p][r] for p in range(4))) / 19 for r in range(5)]
    # v3
    for v in range(54):
        b = 1324 + 6 * v
        o[b] = float(v in openv)
        net = {x for ed in s.road[me] for x in ed}
        o[b + 1] = float(v in openv and v in net)
    for k, p in enumerate(seats):
        oth = set().union(*[own[q] for q in range(4) if q != p])
        oroad = set().union(*[s.road[q] for q in range(4) if q != p])
        dist = {v: 0 for v in own[p] | {x for ed in s.road[p] for x in ed}}
        fr = list(dist)
        for n in range(1, 6):
            nx = []
            for u in fr:
                if u in oth:
                    continue
                for w in g.nb[u]:
                    if w not in dist and tuple(sorted((u, w))) not in oroad:
                        dist[w] = n
                        nx.append(w)
            fr = nx
        for v in range(54):
            o[1324 + 6 * v + 2 + k] = dist.get(v, 5) / 5
    allr = set().union(*s.road)
    ooc = set().union(*[own[q] for q in range(4) if q != me])
    ok = own[me] | ({x for ed in s.road[me] for x in ed} - ooc)
    for i, ed in enumerate(g.edges):
        o[1648 + i] = float(ed not in allr and (ed[0] in ok or ed[1] in ok))
    pl = [sum(s.pl[p][j] for p in range(4)) for j in range(3)]
    pool = [5 - cnt[0], 14 - cnt[1] - sum(s.kn)] + [2 - cnt[2 + j] - pl[j] for j in range(3)]
    pool = [max(0, q) for q in pool]
    U = sum(pool)
    for k, p in enumerate(seats):
        b = 1720 + 9 * k
        h = len(s.dev[p])
        o[b : b + 3] = [x / 2 for x in s.pl[p]]
        held = cnt if k == 0 else [h * x / U if U else 0 for x in pool]
        o[b + 3 : b + 8] = [x / d for x, d in zip(held, DECK)]
        o[b + 8] = (
            float(cnt[0] > 0)
            if k == 0
            else (
                (1 - math.comb(U - pool[0], h) / math.comb(U, h) if math.comb(U, h) else 1.0) if pool[0] > 0 else 0.0
            )
        )
    b = 1756
    o[b : b + 5] = [x / d for x, d in zip(pool, DECK)]
    o[b + 5] = (25 - sum(len(d) for d in s.dev) - sum(s.kn) - sum(pl)) / 25
    o[b + 6] = 1.0
    o[b + 7] = float(s.playeddev)
    bt = [sum(c == x and t == s.turn for c, t in s.dev[me]) for x in DC]
    o[b + 8] = float(sum(bt))
    o[b + 9 : b + 13] = [float(cnt[i] - bt[i]) for i in range(1, 5)]
    o[b + 13 + 3] = 1.0
    return o
