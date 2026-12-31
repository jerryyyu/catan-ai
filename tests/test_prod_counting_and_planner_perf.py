"""Parity and cache-invariant tests for prod counting, card_planner, devcard_planner, and planner speedups."""
from __future__ import annotations

from collections import deque
import json
import math
import random

from catan_ai import card_planner, devcard_planner, openhex_tuned, planner
from catan_ai.engine import RESOURCES, FrozenDict, Game, Resource, freeze
from catan_ai.numeric import csum
from tools.openhex.counting import CountedHistory, counted_events


def _ref_road_distances(state, seat, limit=openhex_tuned.MAX_DISTANCE):
    owner = {}
    blocked = set()
    for s, p in enumerate(state.players):
        for e in p.roads:
            edge = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            owner[edge] = s
        if s != seat:
            blocked |= set(p.settlements) | set(p.cities)
    me = state.players[seat]
    start = {v for e in me.roads for v in e} | set(me.settlements) | set(me.cities)
    dist = dict.fromkeys(start, 0)
    queue = deque(sorted(start))
    neighbors = state.board.neighbors
    while queue:
        u = queue.popleft()
        if u in blocked:
            continue
        for n in neighbors[u]:
            edge = (u, n) if u < n else (n, u)
            o = owner.get(edge)
            if o is not None and o != seat:
                continue
            step = 0 if o == seat else 1
            d = dist[u] + step
            if d > limit or dist.get(n, math.inf) <= d:
                continue
            dist[n] = d
            if step:
                queue.append(n)
            else:
                queue.appendleft(n)
    return dist


def _ref_open_spots(state):
    taken = set()
    for p in state.players:
        taken |= set(p.settlements) | set(p.cities)
    neighbors = state.board.neighbors
    return [v for v in range(len(neighbors)) if v not in taken and not any(n in taken for n in neighbors[v])]


def _ref_spot_values(board, produced):
    pips, kinds = {}, {}
    for t in board.tiles:
        if t.number is None or not isinstance(t.resource, Resource):
            continue
        for v in t.vertices:
            pips[v] = pips.get(v, 0) + 6 - abs(7 - t.number)
            kinds.setdefault(v, set()).add(t.resource)
    return {v: pips[v] + openhex_tuned.NEW_TYPE_PIPS * len(kinds[v] - produced) for v in pips}


def test_road_distances_open_spots_and_spot_values_exact_parity():
    for seed in (7, 42, 99):
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        rng = random.Random(seed)
        for step in range(220):
            if game.winner is not None:
                break
            if step in (16, 60, 120, 190):
                assert openhex_tuned.open_spots(game) == _ref_open_spots(game)
                for seat in range(4):
                    for limit in (2, 3, 5):
                        assert openhex_tuned.road_distances(game, seat, limit) == _ref_road_distances(game, seat, limit)
                    produced = {t.resource for t in game.board.tiles
                                if isinstance(t.resource, Resource) and any(
                                    v in game.players[seat].settlements or v in game.players[seat].cities
                                    for v in t.vertices)}
                    assert openhex_tuned.spot_values(game.board, produced) == _ref_spot_values(game.board, produced)
            seat = game.current
            game.apply(seat, rng.choice(game.legal_actions(seat)))


def test_geometry_bitmask_top3_matches_sort_reference():
    ep = planner.EconomicPlanner(random.Random(0))
    for seed in (5, 42):
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        rng = random.Random(seed)
        for step in range(200):
            if game.winner is not None:
                break
            if step in (16, 80, 160):
                info = planner._board_planner_info(game.board)
                vprod, adj, adj_mask, edge_index = info[0], info[1], info[2], info[3]
                for seat in range(4):
                    got = ep._geometry_uncached(game, seat)
                    # Independent reference with full sites.sort(reverse=True)
                    occ_mask = own_occ = own_roads = enemy_roads = 0
                    for s, p in enumerate(game.players):
                        pm = 0
                        for v in p.settlements:
                            pm |= 1 << v
                        for v in p.cities:
                            pm |= 1 << v
                        occ_mask |= pm
                        if s == seat:
                            own_occ = pm
                        for e in p.roads:
                            bit = 1 << edge_index[(e[0], e[1]) if e[0] < e[1] else (e[1], e[0])]
                            if s == seat:
                                own_roads |= bit
                            else:
                                enemy_roads |= bit
                    enemy_occ = occ_mask & ~own_occ
                    dist = [4] * len(vprod)
                    starts = own_occ
                    for a, b in game.players[seat].roads:
                        if not (enemy_occ & (1 << a)):
                            starts |= 1 << a
                        if not (enemy_occ & (1 << b)):
                            starts |= 1 << b
                    b0 = [v for v in range(len(vprod)) if starts & (1 << v)]
                    for v in b0:
                        dist[v] = 0
                    buckets = [b0, [], [], []]
                    reached = []
                    for cost in range(4):
                        for v in buckets[cost]:
                            if dist[v] != cost:
                                continue
                            reached.append(v)
                            if cost >= 3 or (enemy_occ & (1 << v)):
                                continue
                            for nbr, ebit in adj[v]:
                                if enemy_roads & ebit:
                                    continue
                                cand = cost if (own_roads & ebit) else cost + 1
                                if cand < dist[nbr]:
                                    dist[nbr] = cand
                                    buckets[cand].append(nbr)
                    sites = sorted(
                        [(5 + .3 * vprod[v]) / (1 + dist[v]) for v in reached if not (occ_mask & adj_mask[v])],
                        reverse=True,
                    )
                    ref = csum(val * w for val, w in zip(sites, (1, .4, .15)))
                    assert got == ref
            seat = game.current
            game.apply(seat, rng.choice(game.legal_actions(seat)))


def test_devcard_key_matches_json_equivalence_classes():
    seqs = [
        [],
        [{'type': 'buy_development'}],
        [{'type': 'build_road', 'edge': (1, 2)}, {'type': 'build_settlement', 'vertex': 2}],
        [{'type': 'build_road', 'edge': [1, 2]}, {'type': 'build_settlement', 'vertex': 2}],
        [{'type': 'bank_trade', 'give': 'brick', 'receive': 'ore'}, {'type': 'build_city', 'vertex': 9}],
        [{'type': 'play_development', 'card': 'knight'}, {'type': 'move_robber', 'tile': 4}, {'type': 'steal', 'victim': 2}],
        [{'type': 'play_development', 'card': 'year_of_plenty', 'resources': ['ore', 'grain']}],
        [{'type': 'play_development', 'card': 'year_of_plenty', 'resources': ('ore', 'grain')}],
        [{'type': 'play_development', 'card': 'monopoly', 'resource': 'wool'}],
        [{'type': 'end_turn'}],
        [{'type': 'offer_trade', 'give': {'brick': 1}, 'receive': {'ore': 1}, 'recipient': 2}],
    ]
    for i, a in enumerate(seqs):
        for j, b in enumerate(seqs):
            same_json = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
            same_key = devcard_planner._key(a) == devcard_planner._key(b)
            assert same_key == same_json, f'mismatch on pair ({i}, {j})'


def test_counted_events_tuple_reuse_and_card_planner_o1_cache():
    from tools.openhex.state import Seats

    history = CountedHistory.__new__(CountedHistory)
    history.events, history.counts, history.turn = [], [0, 0, 0, 0], 0
    history.seats, history.me = Seats(['a', 'b', 'c', 'd']), 0
    history.dice, history.accepted, history.counters, history.cursor, history.mapping = True, {}, set(), -1, None
    history.events.append(dict(seat=0, action=dict(type='roll'), resource_deltas=[{'lumber': 1}, {'ore': 2}, {}, {}],
                               counts=[1, 2, 0, 0]))

    class P:
        def __init__(self, n, hand=None):
            self.resource_count, self.resources = n, hand or {}

    hand = dict.fromkeys(RESOURCES, 0)
    hand[Resource.LUMBER] = 1

    class V:
        phase = 'actions'
        players = [P(1, hand), P(2), P(0), P(0)]

    t1 = counted_events(history, V)
    t2 = counted_events(history, V)
    assert t1 is t2  # exact tuple object reused across identical views
    assert all(type(e) is FrozenDict for e in t1)

    card_planner._FOLDS.clear()
    est1 = card_planner.resource_estimates(t1)
    est2 = card_planner.resource_estimates(t2)
    assert est1 == est2
    assert card_planner._FOLDS[id(t1[0])][0] is t1

    # Plain mutable dict events must NEVER enter _FOLDS.
    plain = [dict(seat=0, action=dict(type='roll'), resource_deltas=[{'lumber': 1}, {}, {}, {}], counts=[1, 0, 0, 0])]
    est_plain = card_planner.resource_estimates(plain)
    assert est_plain[0][Resource.LUMBER] == 1.0
    assert id(plain[0]) not in card_planner._FOLDS

    # Extending t1 with a new FrozenDict resumes cleanly and updates the cached tuple.
    ev2 = freeze(dict(seat=1, action=dict(type='roll'), resource_deltas=[{'brick': 1}, {}, {}, {}], counts=[2, 2, 0, 0]))
    t3 = (*t1, ev2)
    est3 = card_planner.resource_estimates(t3)
    assert est3[0][Resource.LUMBER] == 1.0 and est3[0][Resource.BRICK] == 1.0
    assert card_planner._FOLDS[id(t3[0])][0] is t3
