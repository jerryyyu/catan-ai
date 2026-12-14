"""Deep-dive review of OpenHex games we played: opening, income, timeline, plan vs execution, mistake flags.

Input is a decision record: our seat's view at every decision (``decisions.jsonl`` lines with ``decision``,
``state`` and ``reply``), the static board (``board.json``) and the outcome. Live ladder game directories
(``runs/openhex-r14/<game_id>/``) carry exactly that; arena games are replayed from seed and rotation with a
recording bridge (``arena`` subcommand) and checked against the receipt's ``action_trace_sha256``.

Only what our seat could see is used: our own hand and dev cards, public counts (hand sizes, dev counts,
knights, road lengths, bank), the board, dice, and the outcome. Opponents' hands are never inferred beyond
public totals (bank complement).

    python scripts/game_review.py ladder RUNS/openhex-r14/<id> [...] --out DIR [--aggregate]
    python scripts/game_review.py aggregate DIR/*.json --out DIR
    python scripts/game_review.py arena --receipt crl-arm.json --seed S --rotation R --out DIR
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

RES = ('wood', 'brick', 'sheep', 'wheat', 'ore')
TERRAIN = {'forest': 'wood', 'hills': 'brick', 'pasture': 'sheep', 'fields': 'wheat', 'mountains': 'ore'}
PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
COST = {'city': {'ore': 3, 'wheat': 2}, 'settlement': {'wood': 1, 'brick': 1, 'sheep': 1, 'wheat': 1},
        'dev': {'ore': 1, 'sheep': 1, 'wheat': 1}, 'road': {'wood': 1, 'brick': 1}}
BUILD_VALUE = {'city': 3, 'settlement': 2, 'dev': 1, 'road': 0}
LIMITS = {'settlement': 5, 'city': 4, 'road': 15}
SUPPLY = 19
HOARD_TURNS = 3
UNITS = ((1, 0, 0), (0, 1, 0), (0, 0, 1))

Cube = tuple[int, int, int]


# ---------------------------------------------------------------------------------------------------------------
# Geometry (OpenHex cube coordinates: hexes sum 0, vertices sum 1 (A) or 2 (B), edges A-B; see tools/openhex/board)
# ---------------------------------------------------------------------------------------------------------------

def cube(p: dict) -> Cube:
    return int(p['x']), int(p['y']), int(p['z'])


def vertex_hexes(v: Cube) -> list[Cube]:
    x, y, z = v
    if x + y + z == 1:
        return [(x - 1, y, z), (x, y - 1, z), (x, y, z - 1)]
    return [(x - 1, y, z - 1), (x - 1, y - 1, z), (x, y - 1, z - 1)]


def vertex_neighbors(v: Cube) -> list[Cube]:
    sign = 1 if sum(v) == 1 else -1
    return [tuple(a + sign * u for a, u in zip(v, unit)) for unit in UNITS]


def edge_of(pair) -> frozenset:
    return frozenset(cube(p) for p in pair)


class Geo:
    """Static board: tile resources and numbers, land vertices and edges, ports."""

    def __init__(self, board: dict):
        self.tiles: dict[Cube, tuple[str | None, int | None]] = {}
        for t in board['tiles']:
            self.tiles[cube(t['hex'])] = (TERRAIN.get(t['terrain']), t.get('number'))
        self.ports: dict[Cube, str | None] = {}   # vertex -> resource (2:1) or None (3:1)
        for p in board.get('ports', []):
            for v in p['edge']:
                self.ports[cube(v)] = p.get('resource') if int(p['rate']) == 2 else None

    def land(self, v: Cube) -> bool:
        return any(h in self.tiles for h in vertex_hexes(v))

    def land_edge(self, a: Cube, b: Cube) -> bool:
        return any(h in self.tiles for h in set(vertex_hexes(a)) & set(vertex_hexes(b)))

    def produce(self, v: Cube) -> list[tuple[Cube, str, int]]:
        """(hex, resource, number) of the producing hexes at a vertex."""
        out = []
        for h in vertex_hexes(v):
            res, num = self.tiles.get(h, (None, None))
            if res and num:
                out.append((h, res, num))
        return out

    def describe(self, v: Cube) -> str:
        parts = [f'{res} {num}' for _, res, num in self.produce(v)]
        if v in self.ports:
            parts.append(f'port {self.ports[v] + " 2:1" if self.ports[v] else "3:1"}')
        return ', '.join(parts) or 'nothing'

    def pips(self, vertices) -> dict[str, int]:
        out = dict.fromkeys(RES, 0)
        for v in vertices:
            for _, res, num in self.produce(v):
                out[res] += PIPS[num]
        return out


# ---------------------------------------------------------------------------------------------------------------
# Per-snapshot helpers
# ---------------------------------------------------------------------------------------------------------------

def hand_of(state: dict, me: str) -> dict[str, int]:
    p = player(state, me)
    return {r: int((p.get('hand') or {}).get(r, 0)) for r in RES}


def player(state: dict, color: str) -> dict:
    return next(p for p in state['players'] if p['color'] == color)


def occupancy(state: dict) -> dict[Cube, tuple[str, str]]:
    occ = {}
    for s in state['board'].get('settlements', []):
        occ[cube(s['vertex'])] = (s['player'], 'settlement')
    for c in state['board'].get('cities', []):
        occ[cube(c['vertex'])] = (c['player'], 'city')
    return occ


def roads_of(state: dict) -> dict[frozenset, str]:
    return {edge_of(r['edge']): r['player'] for r in state['board'].get('roads', [])}


def dev_bought(p: dict) -> int:
    held = p['devCardCount'] if 'devCardCount' in p else sum((p.get('devCards') or {}).values())
    return int(held) + sum((p.get('playedDevCards') or {}).values())


def public_vp(state: dict, color: str) -> int:
    occ = occupancy(state)
    vp = sum(1 if kind == 'settlement' else 2 for owner, kind in occ.values() if owner == color)
    vp += 2 * (state.get('largestArmyPlayer') == color) + 2 * (state.get('longestRoadPlayer') == color)
    return vp


def hidden_vp(state: dict, color: str) -> int:
    return int((player(state, color).get('devCards') or {}).get('victoryPoint', 0))


def trade_rates(geo: Geo, state: dict, me: str) -> dict[str, int]:
    rates = dict.fromkeys(RES, 4)
    for v, (owner, _) in occupancy(state).items():
        if owner == me and v in geo.ports:
            res = geo.ports[v]
            if res is None:
                rates = {r: min(rate, 3) for r, rate in rates.items()}
            else:
                rates[res] = 2
    return rates


def legal_spots(geo: Geo, state: dict, me: str) -> dict[str, int]:
    """Count of legal placements for each build (0 when the piece limit is reached)."""
    occ = occupancy(state)
    roads = roads_of(state)
    mine_v = {v for v, (o, _) in occ.items() if o == me}
    ends = set()
    for e, o in roads.items():
        if o == me:
            ends |= set(e)
    reach = {v for v in ends if v not in occ or occ[v][0] == me} | mine_v
    n_set = sum(1 for o, k in occ.values() if o == me and k == 'settlement')
    n_city = sum(1 for o, k in occ.values() if o == me and k == 'city')
    n_road = sum(1 for o in roads.values() if o == me)
    settle = [v for v in ends if geo.land(v) and v not in occ and not any(n in occ for n in vertex_neighbors(v))]
    road_edges = set()
    for v in reach:
        for n in vertex_neighbors(v):
            e = frozenset((v, n))
            if e not in roads and geo.land_edge(v, n):
                road_edges.add(e)
    return {'settlement': len(settle) if n_set < LIMITS['settlement'] else 0,
            'city': n_set if n_city < LIMITS['city'] else 0,
            'road': len(road_edges) if n_road < LIMITS['road'] else 0,
            'dev': int((state.get('devCardDeck') or {}).get('remaining', 1) > 0)}


def missing(hand: dict, cost: dict) -> int:
    return sum(max(0, n - hand.get(r, 0)) for r, n in cost.items())


def conversions(hand: dict, cost: dict, rates: dict) -> int:
    """Bank/port trades available from cards not needed for ``cost``."""
    return sum(max(0, hand.get(r, 0) - cost.get(r, 0)) // rates[r] for r in RES)


def reachability(hand: dict, rates: dict, spots: dict) -> dict[str, dict]:
    """Per build: cards missing, whether conversions complete it, and whether a legal spot exists."""
    out = {}
    for build, cost in COST.items():
        miss = missing(hand, cost)
        conv = conversions(hand, cost, rates)
        out[build] = {'missing': miss, 'after_conversion': max(0, miss - conv), 'legal': spots[build] > 0}
    return out


def best_build(reach: dict) -> str | None:
    ok = [b for b, r in reach.items() if r['legal'] and r['after_conversion'] == 0]
    return max(ok, key=BUILD_VALUE.get) if ok else None


def fmt_hand(hand: dict) -> str:
    return ' '.join(f'{r}{hand[r]}' for r in RES if hand.get(r)) or 'empty'


def add(a: dict, b: dict, sign: int = 1) -> dict:
    return {r: a.get(r, 0) + sign * b.get(r, 0) for r in RES}


# ---------------------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------------------

def load_ladder(game_dir: Path) -> dict:
    """A ladder game directory as a review record (never reads anything but the record files)."""
    game_dir = Path(game_dir)
    decisions = [json.loads(line) for line in (game_dir / 'decisions.jsonl').open() if line.strip()]
    board = json.loads((game_dir / 'board.json').read_text())
    summary = json.loads((game_dir / 'summary.json').read_text()) if (game_dir / 'summary.json').exists() else {}
    meta = json.loads((game_dir / 'meta.json').read_text()) if (game_dir / 'meta.json').exists() else {}
    offers = []
    if (game_dir / 'offers.jsonl').exists():
        offers = [json.loads(line) for line in (game_dir / 'offers.jsonl').open() if line.strip()]
    game = summary.get('game') or {}
    me = decisions[0]['your_color']
    names = {p['color']: p['name'] for p in game.get('players', [])}
    winner = (game.get('winner') or {}).get('color')
    return {'source': 'ladder', 'game_id': meta.get('game_id') or game_dir.name, 'me': me, 'board': board,
            'decisions': decisions, 'offers': offers, 'names': names, 'winner': winner,
            'status': game.get('status'), 'final_turn': game.get('turn_number'), 'policy': meta.get('policy'),
            'release': meta.get('release')}


# ---------------------------------------------------------------------------------------------------------------
# Review
# ---------------------------------------------------------------------------------------------------------------

def action_effect(action: dict | None) -> dict:
    """Known effect of our own action on our hand (trades and steals are resolved separately)."""
    t = (action or {}).get('type')
    if t == 'buildRoad':
        return add({}, COST['road'], -1)
    if t == 'buildSettlement':
        return add({}, COST['settlement'], -1)
    if t == 'buildCity':
        return add({}, COST['city'], -1)
    if t == 'buyDevCard':
        return add({}, COST['dev'], -1)
    if t == 'tradeWithBank':
        return add(action.get('requesting') or {}, action.get('offering') or {}, -1)
    if t == 'discardResources':
        return add({}, action.get('resources') or {}, -1)
    if t == 'playYearOfPlenty':
        got = action.get('resources') or {}
        return add({}, Counter(got) if isinstance(got, list) else got)
    return {}


def trade_terms(rec: dict, me: str) -> dict | None:
    """Hand change if the trade at this decision executes, from our side."""
    action = rec['reply'].get('action') or {}
    if action.get('type') == 'proposeTrade':
        return add(action.get('requesting') or {}, action.get('offering') or {}, -1)
    if action.get('type') == 'acceptTrade':
        for t in rec['state'].get('trades') or []:
            if t.get('tradeId') == action.get('tradeId'):
                return add(t.get('offering') or {}, t.get('requesting') or {}, -1)
    return None


def neg_mass(d: dict) -> int:
    return sum(-v for v in d.values() if v < 0)


def review(record: dict) -> dict:
    geo = Geo(record['board'])
    me = record['me']
    recs = record['decisions']
    colors = [p['color'] for p in recs[-1]['state']['players']]
    setup_idx = [i for i, r in enumerate(recs) if r['state'].get('isSetupPhase')]
    first_main = next(i for i, r in enumerate(recs) if not r['state'].get('isSetupPhase'))
    s0 = recs[first_main]['state']
    last = recs[-1]['state']
    final_turn = record.get('final_turn') or last['turnNumber']

    # ---- Opening -------------------------------------------------------------------------------------------
    occ0 = occupancy(s0)
    seats = {}
    for c in colors:
        vs = [v for v, (o, _) in occ0.items() if o == c]
        pips = geo.pips(vs)
        seats[c] = {'settlements': [{'vertex': list(v), 'hexes': geo.describe(v)} for v in vs],
                    'pips': pips, 'total': sum(pips.values()),
                    'ports': sorted({(geo.ports[v] or '3:1') for v in vs if v in geo.ports})}
    ranked = sorted(colors, key=lambda c: -seats[c]['total'])
    ours = seats[me]
    tot = ours['total'] or 1
    p = ours['pips']
    if p['ore'] and p['wheat'] and (p['ore'] + p['wheat'] + p['sheep']) / tot >= 0.6 and (p['ore'] + p['wheat']) / tot >= 0.4:
        archetype = 'city/dev'
    elif p['wood'] and p['brick'] and (p['wood'] + p['brick']) / tot >= 0.45:
        archetype = 'expansion'
    elif any(r in ours['ports'] and p[r] >= 4 for r in RES):
        archetype = 'port'
    else:
        archetype = 'balanced'
    nearest_port = None
    roads0 = {e for e, o in roads_of(s0).items() if o == me}
    frontier = {v for v, (o, _) in occ0.items() if o == me}
    for dist in range(0, 4):
        hit = sorted({(geo.ports[v] or '3:1') for v in frontier if v in geo.ports})
        if hit:
            nearest_port = {'distance_roads': dist, 'ports': hit}
            break
        frontier = {n for v in frontier for n in vertex_neighbors(v) if geo.land(n)} | frontier
    opening = {'seats': seats, 'rank_by_pips': 1 + sum(seats[c]['total'] > ours['total'] for c in colors), 'ranked': ranked, 'archetype': archetype,
               'nearest_port': nearest_port, 'setup_roads': len(roads0),
               'order': [recs[i]['reply']['action'] for i in setup_idx if recs[i]['decision'] == 'setup_settlement']}

    # ---- Walk the record: income residuals, our actions, public timeline ----------------------------------
    base = max(setup_idx) if setup_idx else 0
    income, steals_us, monopoly_got, stolen, trade_done = Counter(), Counter(), Counter(), Counter(), Counter()
    trade_exec: dict[int, bool] = {}
    for i in range(base, len(recs) - 1):
        rec, nxt = recs[i], recs[i + 1]
        h0, h1 = hand_of(rec['state'], me), hand_of(nxt['state'], me)
        action = rec['reply'].get('action') or {}
        resid = add(add(h1, h0, -1), action_effect(action), -1)
        terms = trade_terms(rec, me)
        if terms is not None:
            alt = add(resid, terms, -1)
            if neg_mass(alt) < neg_mass(resid) or (neg_mass(alt) == neg_mass(resid) and
                                                   sum(map(abs, alt.values())) < sum(map(abs, resid.values()))):
                resid = alt
                trade_exec[i] = True
                trade_done.update({r: v for r, v in terms.items() if v})
            else:
                trade_exec[i] = False
        pos = {r: v for r, v in resid.items() if v > 0}
        neg = {r: -v for r, v in resid.items() if v < 0}
        t = action.get('type')
        if t == 'stealFromPlayer':
            steals_us.update(pos)
        elif t == 'playMonopoly':
            monopoly_got.update(pos)
        else:
            income.update(pos)
        stolen.update(neg)

    # Expected income: every roll 1..T against our buildings and the robber as last seen before that roll.
    by_turn = {}
    for r in recs:
        by_turn[r['state']['turnNumber']] = r['state']   # last snapshot of each turn
    snaps = sorted(by_turn.items())
    expected = dict.fromkeys(RES, 0.0)
    blocked_turns, blocked_cards, blocked_by = 0, 0.0, Counter()
    last_turn = last['turnNumber']
    j, cur = 0, s0
    for t in range(1, last_turn + 1):
        while j < len(snaps) and snaps[j][0] < t:
            cur = snaps[j][1]
            j += 1
        robber = cube(cur['board']['robberHex'])
        hit = False
        for v, (o, kind) in occupancy(cur).items():
            if o != me:
                continue
            mult = 2 if kind == 'city' else 1
            for h, res, num in geo.produce(v):
                if h == robber:
                    hit = True
                    blocked_cards += mult * PIPS[num] / 36
                else:
                    expected[res] += mult * PIPS[num] / 36
        blocked_turns += hit
        if hit:
            res, num = geo.tiles[robber]
            blocked_by[f'{res} {num}'] += 1
    dice = {}
    for r in recs:
        d = r['state'].get('dice')
        if d and r['state']['turnNumber'] > 0:
            dice[r['state']['turnNumber']] = d['die1'] + d['die2']
    income_block = {'expected': {r: round(v, 1) for r, v in expected.items()}, 'actual': dict(income),
                    'expected_total': round(sum(expected.values()), 1), 'actual_total': sum(income.values()),
                    'through_turn': last_turn, 'robber_blocked_turns': blocked_turns,
                    'robber_blocked_cards': round(blocked_cards, 1), 'robber_blocked_by_hex': dict(blocked_by), 'steals_by_us': dict(steals_us),
                    'lost_to_steals_or_unattributed': dict(stolen), 'monopoly': dict(monopoly_got),
                    'player_trades_net': dict(trade_done), 'rolls_observed': len(dice),
                    'sevens_observed': sum(1 for v in dice.values() if v == 7)}
    income_block['ratio'] = (round(income_block['actual_total'] / income_block['expected_total'], 2)
                             if income_block['expected_total'] else None)

    # Our actions by turn.
    ours_log = []
    for i, rec in enumerate(recs):
        a = rec['reply'].get('action') or {}
        t = a.get('type')
        if t in ('buildRoad', 'buildSettlement', 'buildCity', 'buyDevCard', 'playKnight', 'playMonopoly',
                 'playYearOfPlenty', 'playRoadBuilding', 'placeFreeRoad', 'tradeWithBank', 'moveRobber',
                 'discardResources') or (t == 'proposeTrade' and trade_exec.get(i)) or (
                     t == 'acceptTrade' and trade_exec.get(i)):
            ours_log.append({'turn': rec['state']['turnNumber'], 'type': t, 'hand_before': hand_of(rec['state'], me),
                             'detail': {k: v for k, v in a.items() if k != 'type'}})
    dev_buys = [e['turn'] for e in ours_log if e['type'] == 'buyDevCard']
    cities = [e['turn'] for e in ours_log if e['type'] == 'buildCity']
    settles = [e['turn'] for e in ours_log if e['type'] == 'buildSettlement']
    roads_built = [e['turn'] for e in ours_log if e['type'] in ('buildRoad', 'placeFreeRoad')]
    played = Counter(e['type'] for e in ours_log if e['type'].startswith('play'))

    # Public timeline for every seat (diffs between consecutive snapshots).
    vp_by_turn = {}
    prev = s0
    events = []
    for turn, st in snaps:
        if turn < s0['turnNumber']:
            continue
        vp_by_turn[turn] = {c: public_vp(st, c) + (hidden_vp(st, c) if c == me else 0) for c in colors}
        po, so = occupancy(prev), occupancy(st)
        for v, (o, k) in so.items():
            if po.get(v) != (o, k):
                events.append({'turn': turn, 'player': o, 'what': k, 'where': geo.describe(v)})
        for c in colors:
            a, b = player(prev, c), player(st, c)
            nb = dev_bought(b) - dev_bought(a)
            if nb > 0:
                events.append({'turn': turn, 'player': c, 'what': f'dev x{nb}', 'where': ''})
            for card, n in (b.get('playedDevCards') or {}).items():
                dn = n - (a.get('playedDevCards') or {}).get(card, 0)
                if dn > 0:
                    events.append({'turn': turn, 'player': c, 'what': f'played {card} x{dn}', 'where': ''})
            dr = sum(o == c for o in roads_of(st).values()) - sum(o == c for o in roads_of(prev).values())
            if dr > 0:
                events.append({'turn': turn, 'player': c, 'what': f'road x{dr}', 'where': ''})
        for key in ('largestArmyPlayer', 'longestRoadPlayer'):
            if st.get(key) != prev.get(key):
                events.append({'turn': turn, 'player': st.get(key), 'what': f'takes {key[:-6]}', 'where': ''})
        prev = st
    races = {}
    for key, field in (('largest_army', 'knightsPlayed'), ('longest_road', 'longestRoadLength')):
        holder_key = 'largestArmyPlayer' if key == 'largest_army' else 'longestRoadPlayer'
        series = {c: [] for c in colors}
        taken = []
        for turn, st in snaps:
            for c in colors:
                val = int(player(st, c).get(field) or 0)
                if not series[c] or series[c][-1][1] != val:
                    series[c].append((turn, val))
            h = st.get(holder_key)
            if not taken or taken[-1][1] != h:
                taken.append((turn, h))
        races[key] = {'series': series, 'holders': taken, 'final_holder': last.get(holder_key),
                      'final': {c: int(player(last, c).get(field) or 0) for c in colors}}

    # ---- Mistake flags -------------------------------------------------------------------------------------
    flags = []

    def ctx(rec):
        st = rec['state']
        h = hand_of(st, me)
        reach = reachability(h, trade_rates(geo, st, me), legal_spots(geo, st, me))
        return st, h, reach

    our_turns = defaultdict(list)
    for i, rec in enumerate(recs):
        st = rec['state']
        if st['currentPlayer'] == me and not st.get('isSetupPhase'):
            our_turns[st['turnNumber']].append(i)
    for i, rec in enumerate(recs):
        a = rec['reply'].get('action') or {}
        t = a.get('type')
        if t == 'buyDevCard':
            st, h, reach = ctx(rec)
            for build in ('city', 'settlement'):
                r = reach[build]
                if r['legal'] and r['after_conversion'] <= 1:
                    short = {k: max(0, n - h[k]) for k, n in COST[build].items()}
                    alt = (f'build the {build} now' if r['after_conversion'] == 0 and r['missing'] == 0 else
                           f'{build} via bank/port trade now' if r['after_conversion'] == 0 else
                           f'save for the {build}: missing only {fmt_hand(short)}')
                    flags.append({'kind': f'near_{build}_dev_buy', 'turn': st['turnNumber'], 'severity': 'high',
                                  'hand': fmt_hand(h), 'did': 'buyDevCard', 'alternative': alt,
                                  'detail': {'missing': r['missing'], 'after_conversion': r['after_conversion']}})
                    break
        if t == 'endTurn':
            st, h, reach = ctx(rec)
            ok = [b for b in ('city', 'settlement', 'dev', 'road') if reach[b]['legal'] and reach[b]['after_conversion'] == 0]
            if ok:
                b = ok[0]
                how = 'directly' if reach[b]['missing'] == 0 else 'with a bank/port trade'
                flags.append({'kind': 'passive_end_turn', 'turn': st['turnNumber'],
                              'severity': 'high' if b in ('city', 'settlement') else 'low', 'hand': fmt_hand(h),
                              'did': 'endTurn', 'alternative': f'{b} affordable {how}', 'detail': {'builds': ok}})
        if t == 'playMonopoly':
            st, h, _ = ctx(rec)
            bank = st.get('bank') or {}
            est = {r: max(0, SUPPLY - int(bank.get(r, 0)) - h[r]) for r in RES}
            rates, spots = trade_rates(geo, st, me), legal_spots(geo, st, me)
            options = {}
            for r in RES:
                after = dict(h)
                after[r] += est[r]
                options[r] = {'est_cards': est[r], 'best_build': best_build(reachability(after, rates, spots)),
                              'city_missing': missing(after, COST['city'])}
            chosen = a.get('resource')
            score = lambda r, options=options: (BUILD_VALUE.get(options[r]['best_build'], -1), -options[r]['city_missing'], options[r]['est_cards'])
            best = max(RES, key=score)
            city_need = max(RES, key=lambda r: COST['city'].get(r, 0) - h[r])
            got = sum(monopoly_got.values())
            flags.append({'kind': 'monopoly_choice', 'turn': st['turnNumber'],
                          'severity': 'high' if score(best)[:2] > score(chosen)[:2] else 'info', 'hand': fmt_hand(h),
                          'did': f'monopoly {chosen} (got {got})',
                          'alternative': (f'{best} (est {est[best]} cards -> {options[best]["best_build"]})'
                                          if best != chosen else 'chosen resource was the best estimate'),
                          'detail': {'options': options, 'city_most_needed': city_need, 'got': got}})
        if t in ('moveRobber', 'playKnight'):
            st = rec['state']
            hx = cube(a['hex'])
            victims = sorted({o for v, (o, _) in occupancy(st).items() if hx in vertex_hexes(v) and o != me})
            vps = {c: public_vp(st, c) for c in colors if c != me}
            leader = max(vps, key=vps.get)
            res, num = geo.tiles.get(hx, (None, None))
            target = None
            for nx in recs[i + 1:i + 3]:
                na = nx['reply'].get('action') or {}
                if na.get('type') == 'stealFromPlayer':
                    target = na.get('target')
                    break
            sev = 'info'
            others = sorted(vps.values(), reverse=True)
            if leader not in victims and others[0] > others[1] and vps[leader] >= public_vp(st, me):
                sev = 'medium'
            flags.append({'kind': 'robber', 'turn': st['turnNumber'], 'severity': sev, 'hand': fmt_hand(hand_of(st, me)),
                          'did': f'{"knight" if t == "playKnight" else "robber"} on {res} {num}, steal {target}',
                          'alternative': '' if sev == 'info' else f'block leader {leader} ({vps[leader]} public VP)',
                          'detail': {'victims': victims, 'leader': leader, 'public_vp': vps,
                                     'target_hand': player(st, target).get('handSize') if target else None}})
        if t == 'discardResources':
            st = rec['state']
            flags.append({'kind': 'discard', 'turn': st['turnNumber'], 'severity': 'medium',
                          'hand': fmt_hand(hand_of(st, me)), 'did': f'discarded {fmt_hand(a.get("resources") or {})}',
                          'alternative': 'spend or convert before the 7', 'detail': {'cards': sum((a.get('resources') or {}).values())}})
        if rec['decision'] == 'trade_response' and t in ('acceptTrade', 'rejectTrade'):
            st, h, reach = ctx(rec)
            terms = None
            for tr in st.get('trades') or []:
                if tr.get('tradeId') == a.get('tradeId'):
                    terms = add(tr.get('offering') or {}, tr.get('requesting') or {}, -1)
            if terms is None or any(h[r] + terms[r] < 0 for r in RES):
                continue
            after = add(h, terms)
            reach2 = reachability(after, trade_rates(geo, st, me), legal_spots(geo, st, me))
            b0, b1 = best_build(reach), best_build(reach2)
            v0, v1 = BUILD_VALUE.get(b0, -1), BUILD_VALUE.get(b1, -1)
            if t == 'rejectTrade' and v1 >= 2 and v1 > v0:
                flags.append({'kind': 'costly_reject', 'turn': st['turnNumber'], 'severity': 'medium', 'hand': fmt_hand(h),
                              'did': f'rejected trade {a.get("tradeId")}', 'alternative': f'accept -> {b1} affordable',
                              'detail': {'terms': terms}})
            if t == 'acceptTrade' and v1 < v0 and v0 >= BUILD_VALUE['settlement']:
                flags.append({'kind': 'costly_accept', 'turn': st['turnNumber'], 'severity': 'medium', 'hand': fmt_hand(h),
                              'did': f'accepted trade {a.get("tradeId")}', 'alternative': f'reject: kept {b0} affordable',
                              'detail': {'terms': terms}})

    # City skipped: a city was reachable (directly or by conversion) during our turn but none was built.
    near_city_turns = {f['turn'] for f in flags if f['kind'] == 'near_city_dev_buy' and f['detail']['after_conversion'] == 0}
    city_affordable = []
    for t in sorted(our_turns):
        idx = our_turns[t]
        acts = [(recs[i]['reply'].get('action') or {}).get('type') for i in idx]
        reach_at = [(i, ctx(recs[i])) for i in idx if recs[i]['decision'] == 'actions']
        direct = [i for i, (_, h, rc) in reach_at if rc['city']['legal'] and rc['city']['missing'] == 0]
        conv = [i for i, (_, h, rc) in reach_at if rc['city']['legal'] and rc['city']['after_conversion'] == 0]
        if direct:
            city_affordable.append(t)
        if conv and 'buildCity' not in acts and t not in near_city_turns:
            st, h, rc = ctx(recs[conv[0]])
            did = [a for a in acts if a in ('buildSettlement', 'buyDevCard', 'buildRoad', 'tradeWithBank', 'endTurn')]
            flags.append({'kind': 'city_skipped', 'turn': t, 'severity': 'medium' if rc['city']['missing'] else 'high',
                          'hand': fmt_hand(h), 'did': ', '.join(dict.fromkeys(did)),
                          'alternative': 'city ' + ('directly' if not rc['city']['missing'] else
                                                    f'via {rc["city"]["missing"]} bank/port trade(s)'),
                          'detail': {'actions': acts}})

    # Idle hoards: a resource >= 3 at the start of HOARD_TURNS+ consecutive own turns.
    turn_list = sorted(our_turns)
    streaks: dict[str, list[int]] = {r: [] for r in RES}

    def close_streak(r):
        s = streaks[r]
        if len(s) >= HOARD_TURNS:
            conv_turns = []
            for t in s:
                for i in our_turns[t]:
                    st, h, reach = ctx(recs[i])
                    rates = trade_rates(geo, st, me)
                    if h[r] < rates[r]:
                        continue
                    spots = legal_spots(geo, st, me)
                    for build in ('city', 'settlement', 'dev'):
                        if reach[build]['missing'] == 0 or not reach[build]['legal']:
                            continue
                        cost = COST[build]
                        trades = (h[r] - cost.get(r, 0)) // rates[r]
                        if trades >= reach[build]['missing'] and spots[build]:
                            conv_turns.append({'turn': t, 'build': build, 'hand': fmt_hand(h), 'rate': rates[r]})
                            break
                    else:
                        continue
                    break
            flags.append({'kind': 'idle_hoard', 'turn': s[0], 'severity': 'high' if conv_turns else 'low',
                          'hand': f'{r} >= 3 on own turns {s[0]}..{s[-1]}', 'did': f'held {r} for {len(s)} turns',
                          'alternative': ('; '.join(f't{c["turn"]}: {c["rate"]}:1 {r} -> {c["build"]}' for c in conv_turns)
                                          or 'no single conversion completed a build'),
                          'detail': {'resource': r, 'turns': list(s), 'max_held': None, 'conversion_turns': conv_turns}})
        streaks[r] = []
    for t in turn_list:
        h = hand_of(recs[our_turns[t][0]]['state'], me)
        for r in RES:
            if h[r] >= 3:
                streaks[r].append(t)
            else:
                close_streak(r)
    for r in RES:
        close_streak(r)

    # Lost races.
    for key, label, need in (('largest_army', 'knights', 3), ('longest_road', 'road length', 5)):
        race = races[key]
        mine = race['final'][me]
        holder = race['final_holder']
        if mine >= need - 1 and holder not in (me, None):
            hv = race['final'].get(holder, 0) if holder else 0
            took = next((t for t, h in reversed(race['holders']) if h == holder), None)
            tie = holder is not None and mine == hv
            invested = played['playKnight'] if key == 'largest_army' else len(roads_built)
            flags.append({'kind': f'lost_{key}', 'turn': took or last_turn, 'severity': 'high' if mine >= need else 'medium',
                          'hand': '', 'did': f'{label} {mine} ({invested} {"knights played" if key == "largest_army" else "roads built"})',
                          'alternative': (f'{holder} holds with {hv}' + (' (tie: holder got there first)' if tie else '')
                                          if holder else 'nobody holds it'),
                          'detail': {'ours': mine, 'holder': holder, 'holder_value': hv, 'tie': tie, 'taken_turn': took}})

    flags.sort(key=lambda f: (f['turn'], f['kind']))

    # ---- Plan vs execution ---------------------------------------------------------------------------------
    deviations = []
    if archetype == 'city/dev':
        if not cities:
            deviations.append('city/dev opening but no city built')
        elif cities[0] > 30:
            deviations.append(f'city/dev opening but first city only at turn {cities[0]}')
        if len(cities) <= 1 and len(dev_buys) >= 4:
            deviations.append(f'{len(dev_buys)} dev cards vs {len(cities)} city: ore/wheat went to devs, not cities')
    if archetype == 'expansion' and len(settles) < 2:
        deviations.append(f'expansion opening but only {len(settles)} settlements built')
    if income_block['ratio'] is not None and income_block['ratio'] < 0.8:
        deviations.append(f'income {income_block["actual_total"]} vs {income_block["expected_total"]} expected')
    first_ge3 = {r: next((t for t in sorted(our_turns) if any(hand_of(recs[i]['state'], me)[r] >= 3 for i in our_turns[t])),
                         None) for r in RES}
    plan = {'archetype': archetype, 'first_city_turn': cities[0] if cities else None, 'cities': len(cities),
            'city_affordable_turns': city_affordable, 'first_own_turn_holding_3': first_ge3,
            'settlements_built': len(settles), 'roads_built': len(roads_built), 'dev_bought': len(dev_buys),
            'dev_buy_turns': dev_buys, 'dev_played': dict(played), 'deviations': deviations}

    # ---- Verdict ------------------------------------------------------------------------------------------
    won = record.get('winner') == me
    final_vp = {c: public_vp(last, c) + (hidden_vp(last, c) if c == me else 0) for c in colors}
    high = [f for f in flags if f['severity'] == 'high']
    causes = []
    ratio = income_block['ratio']
    if ratio is not None and ratio < 0.8:
        causes.append(f'dice/income shortfall (received {ratio:.0%} of expected production)')
    key_res = {'city/dev': ('ore', 'wheat'), 'expansion': ('wood', 'brick')}.get(archetype, ())
    for r in key_res:
        if expected[r] >= 4 and income.get(r, 0) < 0.6 * expected[r]:
            causes.append(f'{r} income shortfall ({income.get(r, 0)} of {expected[r]:.1f} expected; key to the {archetype} plan)')
    others_mean = sum(seats[c]['total'] for c in colors if c != me) / 3
    if ours['total'] <= others_mean - 2:
        causes.append(f'weak opening ({ours["total"]} pips vs {others_mean:.1f} others\' mean)')
    if high:
        kinds = Counter(f['kind'] for f in high)
        causes.append('decisions: ' + ', '.join(f'{k} x{n}' for k, n in kinds.most_common()))
    if not causes:
        causes.append('opponent pace (no income shortfall, opening or high-severity decision flag)')
    resources_short = sorted(RES, key=lambda r: income.get(r, 0) - expected[r])[:2]
    pip_list = ', '.join(f'{c} {seats[c]["total"]}' for c in ranked)
    verdict = (f'{"WON" if won else "LOST"} ({final_vp[me]} VP incl. hidden; winner {record.get("winner")}). '
               f'Opening: {archetype}, {ours["total"]} pips, rank {opening["rank_by_pips"]}/4 '
               f'({pip_list}). '
               f'Execution: {len(cities)} cities (first t{plan["first_city_turn"]}), {len(settles)} settlements, '
               f'{len(dev_buys)} devs bought. Income {income_block["actual_total"]} vs {income_block["expected_total"]} '
               f'expected (largest gaps: {", ".join(f"{r} {income.get(r, 0)}/{expected[r]:.0f}" for r in resources_short)}). '
               + ('Plan deviations: ' + '; '.join(deviations) + '. ' if deviations else '')
               + 'Main cause: ' + '; '.join(causes) + '.')
    return {'game_id': record['game_id'], 'source': record['source'], 'me': me, 'won': won, 'winner': record.get('winner'),
            'names': record.get('names') or {}, 'final_turn': final_turn, 'final_vp_seen': final_vp,
            'opening': opening, 'income': income_block, 'our_actions': ours_log, 'public_events': events,
            'vp_by_turn': vp_by_turn, 'races': races, 'plan': plan, 'flags': flags,
            'offers': record.get('offers') or [], 'verdict': verdict}


# ---------------------------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------------------------

def render(rv: dict) -> str:
    me = rv['me']
    o = rv['opening']
    out = [f'# Game review {rv["game_id"]} ({rv["source"]})', '',
           f'We are **{me}**; winner **{rv["winner"]}** ({rv["names"].get(rv["winner"], "")}); final turn {rv["final_turn"]}.',
           '', '## Verdict', '', rv['verdict'], '', '## Opening', '',
           f'Archetype: **{o["archetype"]}**; pip rank {o["rank_by_pips"]}/4. Nearest port: {o["nearest_port"]}.', '',
           '| seat | settlements | ' + ' | '.join(RES) + ' | total | ports |',
           '|---|---|' + '---|' * len(RES) + '---|---|']
    for c in o['ranked']:
        s = o['seats'][c]
        name = f'**{c}**' if c == me else c
        out.append(f'| {name} | ' + '<br>'.join(x['hexes'] for x in s['settlements']) + ' | '
                   + ' | '.join(str(s['pips'][r]) for r in RES) + f' | {s["total"]} | {", ".join(s["ports"]) or "-"} |')
    inc = rv['income']
    out += ['', '## Income', '',
            f'Through turn {inc["through_turn"]}: received **{inc["actual_total"]}** production cards vs '
            f'**{inc["expected_total"]}** expected (ratio {inc["ratio"]}). Robber on our hexes {inc["robber_blocked_turns"]} '
            f'turns (~{inc["robber_blocked_cards"]} cards; by hex {inc["robber_blocked_by_hex"]}). Rolls observed {inc["rolls_observed"]}, sevens {inc["sevens_observed"]}.', '',
            '| resource | expected | received | steals by us | monopoly | player trades net | lost (steals/unattributed) |',
            '|---|---|---|---|---|---|---|']
    for r in RES:
        out.append(f'| {r} | {inc["expected"][r]} | {inc["actual"].get(r, 0)} | {inc["steals_by_us"].get(r, 0)} | '
                   f'{inc["monopoly"].get(r, 0)} | {inc["player_trades_net"].get(r, 0)} | '
                   f'{inc["lost_to_steals_or_unattributed"].get(r, 0)} |')
    p = rv['plan']
    out += ['', '## Plan vs execution', '',
            f'- first city: turn {p["first_city_turn"]}; cities {p["cities"]}; settlements built {p["settlements_built"]}; '
            f'roads {p["roads_built"]}',
            f'- own turns where a city was directly affordable: {p["city_affordable_turns"]}',
            '- first own turn holding >= 3: ' + ', '.join(f'{r} t{t}' for r, t in p['first_own_turn_holding_3'].items()), f'- dev cards bought {p["dev_bought"]} (turns {p["dev_buy_turns"]}); played {p["dev_played"]}']
    out += [f'- **deviation:** {d}' for d in p['deviations']] or ['- no deviation flagged']
    out += ['', '## Mistake flags', '', '| turn | flag | severity | hand | did | alternative |', '|---|---|---|---|---|---|']
    for f in rv['flags']:
        out.append(f'| {f["turn"]} | {f["kind"]} | {f["severity"]} | {f["hand"]} | {f["did"]} | {f["alternative"]} |')
    mono = [f for f in rv['flags'] if f['kind'] == 'monopoly_choice']
    for f in mono:
        out += ['', f'Monopoly at turn {f["turn"]} (estimated opponents\' cards from bank complement):', '',
                '| resource | est. cards | best build after | city missing after |', '|---|---|---|---|']
        for r, v in f['detail']['options'].items():
            out.append(f'| {r} | {v["est_cards"]} | {v["best_build"]} | {v["city_missing"]} |')
    out += ['', '## Races', '']
    for key, race in rv['races'].items():
        holders = ', '.join(f't{t}: {h}' for t, h in race['holders'])
        finals = ', '.join(f'{c} {v}' for c, v in race['final'].items())
        out.append(f'- **{key}**: final {finals}; holder history {holders}')
        ours = ', '.join(f't{t}:{v}' for t, v in race['series'][me])
        out.append(f'  - ours over time: {ours}')
    out += ['', '## VP by turn (public; ours includes hidden VP cards)', '',
            '| turn | ' + ' | '.join(rv['vp_by_turn'][next(iter(rv['vp_by_turn']))].keys()) + ' |',
            '|---|' + '---|' * 4]
    shown = None
    for t, vps in rv['vp_by_turn'].items():
        if vps == shown:
            continue
        shown = vps
        out.append(f'| {t} | ' + ' | '.join(str(v) for v in vps.values()) + ' |')
    out += ['', '## Our actions', '', '| turn | action | hand before | detail |', '|---|---|---|---|']
    for e in rv['our_actions']:
        detail = json.dumps(e['detail'], separators=(',', ':')) if e['detail'] else ''
        out.append(f'| {e["turn"]} | {e["type"]} | {fmt_hand(e["hand_before"])} | {detail[:80]} |')
    out += ['', '## Our trade offers', '', '| trade | offered | requested | to | accepting | rejected |', '|---|---|---|---|---|---|']
    for of in rv['offers']:
        a, tr = of['action'], of.get('trade') or {}
        out.append(f'| {of.get("trade_id")} | {fmt_hand(a.get("offering") or {})} | {fmt_hand(a.get("requesting") or {})} | '
                   f'{of.get("recipient")} | {tr.get("accepting")} | {tr.get("rejected")} |')
    out += ['', '## Public builds (all seats)', '', '| turn | seat | what | where |', '|---|---|---|---|']
    for e in rv['public_events']:
        out.append(f'| {e["turn"]} | {e["player"]} | {e["what"]} | {e["where"]} |')
    return '\n'.join(out) + '\n'


def aggregate(reviews: list[dict]) -> dict:
    n = len(reviews)
    flag_freq = Counter()
    flag_games = Counter()
    by_arch = defaultdict(lambda: [0, 0])
    by_flag = defaultdict(lambda: [0, 0, 0, 0])   # with: games, wins; without: games, wins
    kinds = sorted({f['kind'] for rv in reviews for f in rv['flags'] if f['severity'] != 'info'})
    for rv in reviews:
        present = {f['kind'] for f in rv['flags'] if f['severity'] != 'info'}
        for f in rv['flags']:
            if f['severity'] != 'info':
                flag_freq[f['kind']] += 1
        flag_games.update(present)
        a = by_arch[rv['opening']['archetype']]
        a[0] += 1
        a[1] += rv['won']
        for k in kinds:
            row = by_flag[k]
            if k in present:
                row[0] += 1
                row[1] += rv['won']
            else:
                row[2] += 1
                row[3] += rv['won']
    return {'games': n, 'wins': sum(rv['won'] for rv in reviews), 'flag_count': dict(flag_freq),
            'flag_games': dict(flag_games), 'by_archetype': {k: v for k, v in by_arch.items()},
            'by_flag': {k: v for k, v in by_flag.items()},
            'per_game': [{'game_id': rv['game_id'], 'won': rv['won'], 'archetype': rv['opening']['archetype'],
                          'pip_rank': rv['opening']['rank_by_pips'], 'income_ratio': rv['income']['ratio'],
                          'cities': rv['plan']['cities'], 'devs': rv['plan']['dev_bought'],
                          'high_flags': sum(f['severity'] == 'high' for f in rv['flags'])} for rv in reviews]}


def render_aggregate(agg: dict) -> str:
    rate = lambda w, g: f'{w}/{g}' if g else '-'
    out = [f'# Aggregate review ({agg["games"]} games, {agg["wins"]} wins)', '',
           'Descriptive only: small samples, flags are heuristics. Each flag is a candidate hypothesis for a fork test.', '',
           '## Per game', '', '| game | won | archetype | pip rank | income ratio | cities | devs | high flags |',
           '|---|---|---|---|---|---|---|---|']
    for g in agg['per_game']:
        out.append(f'| {g["game_id"]} | {g["won"]} | {g["archetype"]} | {g["pip_rank"]} | {g["income_ratio"]} | '
                   f'{g["cities"]} | {g["devs"]} | {g["high_flags"]} |')
    out += ['', '## Archetypes', '', '| archetype | games | wins |', '|---|---|---|']
    for k, (g, w) in sorted(agg['by_archetype'].items()):
        out.append(f'| {k} | {g} | {w} |')
    out += ['', '## Flags', '', '| flag | occurrences | games with | win rate with | win rate without |', '|---|---|---|---|---|']
    for k in sorted(agg['flag_count'], key=lambda k: -agg['flag_count'][k]):
        gw, ww, go, wo = agg['by_flag'][k]
        out.append(f'| {k} | {agg["flag_count"][k]} | {agg["flag_games"][k]} | {rate(ww, gw)} | {rate(wo, go)} |')
    return '\n'.join(out) + '\n'


# ---------------------------------------------------------------------------------------------------------------
# Arena replay
# ---------------------------------------------------------------------------------------------------------------

def record_arena(row: dict, matchup: dict, max_actions: int) -> dict:
    """Replay one arena game from seed and rotation with our seat's bridge recording every decision.

    Determinism is checked against the receipt row's ``action_trace_sha256`` (``fidelity`` in the record).
    Needs the same environment as the run (catanrl checkpoint, cython engine, PYTHONHASHSEED=0)."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / 'src'))
    from tools.openhex import arena
    from tools.openhex.client import LocalTable

    seed, rotation = int(row['seed']), int(row['rotation'])
    specs = [matchup['candidate'], *matchup['opponents']]
    table = LocalTable(seed, max_actions=max_actions)
    colors = table.colors
    by_position = arena.seat_assignment(specs, rotation)
    decisions = []
    for position, color in enumerate(colors):
        slot = (position - rotation) % 4
        seat = arena.make_seat(by_position[position], table, color, arena.participant_seed(seed, rotation, slot),
                               f'arena-{seed}-r{rotation}-{color}')
        if position == rotation:
            bridge = seat.bridge
            inner = bridge.decide

            def decide(state, me, board, _inner=inner, **kw):
                reply = _inner(state, me, board, **kw)
                decisions.append(json.loads(json.dumps({'decision': kw.get('decision') or reply.get('decision'),
                                                        'state': state, 'reply': reply, 'your_color': me},
                                                       default=str)))
                return reply
            bridge.decide = decide
        table.seats[color] = seat
    outcome = table.play()
    me = colors[rotation]
    board = table.static_board()
    sha = hashlib.sha256(json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    for seat in table.seats.values():
        close = getattr(seat, 'close', None)
        if callable(close):
            close()
    return {'source': 'arena', 'game_id': f'arena-{seed}-r{rotation}', 'me': me, 'board': board,
            'decisions': decisions, 'offers': [], 'names': dict(zip(colors, by_position)),
            'winner': outcome['winner'], 'final_turn': outcome['turns'],
            'fidelity': {'action_trace_sha256': sha, 'receipt': row.get('action_trace_sha256'),
                         'match': sha == row.get('action_trace_sha256')}}


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------

def write_review(rv: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{rv["game_id"]}.md').write_text(render(rv))
    (out / f'{rv["game_id"]}.json').write_text(json.dumps(rv, indent=1, default=list))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    lad = sub.add_parser('ladder', help='review ladder game directories')
    lad.add_argument('games', nargs='+', type=Path)
    lad.add_argument('--out', type=Path, required=True)
    lad.add_argument('--aggregate', action='store_true', help='also write aggregate.md/json over these games')
    lad.add_argument('--include-unfinished', action='store_true')
    agg = sub.add_parser('aggregate', help='aggregate review JSONs')
    agg.add_argument('reviews', nargs='+', type=Path)
    agg.add_argument('--out', type=Path, required=True)
    ar = sub.add_parser('arena', help='replay arena games from a receipt and review them')
    ar.add_argument('--receipt', type=Path, required=True)
    ar.add_argument('--seed', type=int, action='append', required=True)
    ar.add_argument('--rotation', type=int, action='append', help='default: all four')
    ar.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    reviews = []
    if args.cmd == 'ladder':
        for g in args.games:
            if not (g / 'decisions.jsonl').exists():
                continue
            rec = load_ladder(g)
            if rec['status'] != 'completed' and not args.include_unfinished:
                print(f'skip {g.name}: status {rec["status"]}')
                continue
            rv = review(rec)
            write_review(rv, args.out)
            reviews.append(rv)
            print(f'{rv["game_id"]}: {rv["verdict"][:160]}')
    elif args.cmd == 'aggregate':
        reviews = [json.loads(p.read_text()) for p in args.reviews if p.name != 'aggregate.json']
    else:
        receipt = json.loads(args.receipt.read_text())
        rotations = set(args.rotation or range(4))
        for row in receipt['per_game']:
            if row['seed'] in args.seed and row['rotation'] in rotations:
                rec = record_arena(row, receipt['matchup'], int(receipt.get('max_actions', 5000)))
                rv = review(rec)
                rv['fidelity'] = rec['fidelity']
                write_review(rv, args.out)
                reviews.append(rv)
                print(f'{rv["game_id"]}: fidelity {rec["fidelity"]["match"]}; {rv["verdict"][:120]}')
    if args.cmd == 'aggregate' or getattr(args, 'aggregate', False) or args.cmd == 'arena':
        a = aggregate(reviews)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'aggregate.md').write_text(render_aggregate(a))
        (args.out / 'aggregate.json').write_text(json.dumps(a, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
