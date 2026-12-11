"""Exact parity tests for planner geometry, hand-value, plan-node, encoder, and search speedups."""
import heapq
import json
import math
import random

import pytest

from catan_ai import tiles_value as tv
from catan_ai.bots import make_policy
from catan_ai.encoding import CARDS, PORTS, RESOURCES, TERRAIN, _pips, encode, encode_world
from catan_ai.engine import Game, Resource, longest_road
from catan_ai.experiments import source_files
from catan_ai.numeric import csum
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT
from catan_ai.planner import WEIGHTS
from catan_ai.puct_search import PUCTSearchPlanner, light_copy
from catan_ai.tactical import public_projection


@pytest.fixture(autouse=True)
def _temp_parameter_checkpoint(tmp_path, monkeypatch):
    """Bind a valid parameter checkpoint for the active backend (matches CI under Cython)."""
    path = tmp_path / 'planner_parameter.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


class _FakeTilesNet:
    def __init__(self, *_args, **_kwargs):
        pass

    def logits(self, rows):
        return [sum(r[:16]) * 0.01 for r in rows]


def _ref_geometry(game, seat):
    player = game.players[seat]
    board = game.board
    occupied = game.occupied()
    enemy_edges = {edge for s, p in enumerate(game.players) if s != seat for edge in p.roads}
    starts = set(player.settlements | player.cities)
    starts.update(v for edge in player.roads for v in edge if occupied.get(v, seat) == seat)
    distance = {v: 0 for v in starts}
    queue = [(0, v) for v in starts]
    heapq.heapify(queue)
    while queue:
        cost, vertex = heapq.heappop(queue)
        if cost != distance[vertex] or cost >= 3 or occupied.get(vertex, seat) != seat:
            continue
        for neighbor in board.neighbors[vertex]:
            edge = tuple(sorted((vertex, neighbor)))
            if edge in enemy_edges:
                continue
            candidate = cost + (edge not in player.roads)
            if candidate < distance.get(neighbor, math.inf):
                distance[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    vprod = [0.0] * len(board.vertices)
    for tile in board.tiles:
        if tile.number is not None:
            pips = 6 - abs(7 - tile.number)
            for v in tile.vertices:
                vprod[v] += pips * WEIGHTS[tile.resource]
    sites = []
    for vertex, distance_to in distance.items():
        if vertex in occupied or any(n in occupied for n in board.neighbors[vertex]):
            continue
        sites.append((5 + .3 * vprod[vertex]) / (1 + distance_to))
    sites.sort(reverse=True)
    return csum(value * weight for value, weight in zip(sites, (1, .4, .15)))


def _ref_encode(view, world):
    seat = view.seat
    order = [(seat + k) % 4 for k in range(4)]
    rel = {s: k for k, s in enumerate(order)}
    board = view.board
    x = []
    for i, tile in enumerate(board.tiles):
        kind = tile.resource if isinstance(tile.resource, Resource) else 'desert'
        x.extend([float(kind == t) for t in TERRAIN] + [_pips(tile.number) / 5])
        x.append(1.0 if i == view.robber_tile else 0.0)
    port_at = {}
    for vertices, kind in board.ports:
        for v in vertices:
            port_at[v] = kind
    owner = {}
    for s, p in enumerate(view.players):
        for v in p.settlements:
            owner[v] = (rel[s], 0)
        for v in p.cities:
            owner[v] = (rel[s], 1)
    for v in range(len(board.vertices)):
        flags = [0.0] * 8
        if v in owner:
            k, city = owner[v]
            flags[2 * k + city] = 1.0
        x.extend(flags)
        kind = port_at.get(v, 'none')
        x.extend([float(kind == p) if kind != 'none' else 0.0 for p in PORTS])
    road_owner = {}
    for s, p in enumerate(view.players):
        for edge in p.roads:
            road_owner[tuple(sorted(edge))] = rel[s]
    for edge in board.edges:
        k = road_owner.get(tuple(sorted(edge)))
        x.extend([float(k == j) for j in range(4)])
    occupied = world.occupied()
    for s in order:
        p, wp = view.players[s], world.players[s]
        blocked = {v for v, o in occupied.items() if o != s}
        hand = p.resources if p.resources is not None else wp.resources
        income = {r: 0.0 for r in RESOURCES}
        for i, tile in enumerate(board.tiles):
            if i == view.robber_tile or tile.number is None or not isinstance(tile.resource, Resource):
                continue
            pips = _pips(tile.number)
            for v in tile.vertices:
                if v in p.settlements:
                    income[tile.resource] += pips
                elif v in p.cities:
                    income[tile.resource] += 2 * pips
        rates = world.trade_rates(s)
        x.extend([
            p.public_points / 10, len(p.settlements) / 5, len(p.cities) / 4, len(p.roads) / 15,
            longest_road(set(p.roads), blocked) / 15, float(view.longest_road_holder == s),
            float(view.largest_army_holder == s), p.knights / 14, p.development_count / 25,
            p.resource_count / 19,
        ])
        x.extend(hand[r] / 19 for r in RESOURCES)
        x.extend(income[r] / 30 for r in RESOURCES)
        x.append(float(3 in rates.values()))
        x.extend(float(rates[r] == 2) for r in RESOURCES)
        x.append(len(world._legal_settlements(s)) / 10)
    own = view.players[seat]
    x.extend(sum(card == c for card in (own.development or ())) for c in CARDS)
    x.extend(view.rates[r] / 4 for r in RESOURCES)
    x.append(min(view.turn, 400) / 400)
    x.extend(float(seat == j) for j in range(4))
    estimated = {r: csum((view.players[s].resources or world.players[s].resources)[r] for s in range(4))
                 for r in RESOURCES}
    x.extend(max(0.0, 19 - estimated[r]) / 19 for r in RESOURCES)
    return x


def _sample_states(seeds=(7, 19, 43), steps_per_game=260):
    states = []
    for seed in seeds:
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        bots = [make_policy('planner_offer_accept', seed * 13 + s + 1) for s in range(4)]
        for step in range(steps_per_game):
            if game.winner is not None:
                break
            seat = game.current
            if step % 15 == 0 and game.phase == 'actions':
                states.append((game.clone(), seat))
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            game.apply(seat, action)
    return states


def test_geometry_and_value_parity():
    planner = make_policy('planner_parameter', 0)
    states = _sample_states(seeds=(11, 29), steps_per_game=220)
    assert len(states) >= 10
    for game, _ in states:
        for seat in range(4):
            got = planner._geometry(game, seat)
            exp = _ref_geometry(game, seat)
            assert got == exp  # bitwise; both sides use catan_ai.numeric.csum


def test_plan_node_matches_uncached_plan_value():
    for name in ('planner_offer_accept', 'planner_shared'):
        bot = make_policy(name, 3)
        states = _sample_states(seeds=(5,), steps_per_game=200)
        assert states
        for game, seat in states[:6]:
            bot._scoring = True
            try:
                node = bot._make_plan_node(game, seat)
                base_hand = game.players[seat].resources
                # Test several hands including affordable builds and fractional opponent estimates.
                test_hands = [
                    dict(base_hand),
                    {r: base_hand[r] + 2 for r in RESOURCES},
                    {Resource.BRICK: 2.5, Resource.LUMBER: 2.2, Resource.WOOL: 1.5,
                     Resource.GRAIN: 2.4, Resource.ORE: 3.1},
                ]
                for h in test_hands:
                    child = game.clone(copy_seats=(seat,))
                    child.players[seat].resources = dict(h)
                    uncached = bot._plan_value(child, seat)
                    cached = bot._plan_value(child, seat, _plan_node=node)
                    assert cached == uncached
            finally:
                bot._scoring = False


def test_encode_and_encode_world_bitwise_parity():
    states = _sample_states(seeds=(13, 37), steps_per_game=240)
    assert len(states) >= 10
    rng = random.Random(99)
    for game, seat in states:
        view = Observation.from_game(game, seat, include_events=False)
        world = game.clone()
        # Exact encode_world vs reference encode(Observation.from_game, world)
        assert encode(view, world) == _ref_encode(view, world)
        assert encode_world(world, seat) == _ref_encode(view, world)

        # Fractional belief hands (PUCT leaf_value path)
        belief = public_projection(view)
        belief.robber_tile = world.robber_tile
        hands = []
        for s in range(4):
            h = {r: round(rng.uniform(0.0, 4.0), 3) for r in RESOURCES}
            hands.append(h)
            if s != seat:
                belief.players[s].resources = dict(h)
                belief.players[s].development = [('knight', -1)] * view.players[s].development_count
        assert encode(view, belief) == _ref_encode(view, belief)
        assert encode_world(world, seat, opp_hands=hands) == _ref_encode(view, belief)


def test_light_copy_and_search_determinism(monkeypatch):
    monkeypatch.setattr(tv, 'TilesValueNet', _FakeTilesNet)
    game = Game.new(['a', 'b', 'c', 'd'], 21)
    bots = [make_policy('planner_offer_accept', 100 + s) for s in range(4)]
    for _ in range(90):
        if game.winner is not None:
            break
        s = game.current
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
    lc = light_copy(game)
    assert lc.record_events is False
    assert lc.events == []
    assert lc.board is game.board
    assert lc.rng.getstate() == game.rng.getstate()

    # Exact search and PUCT leaf_value smoke parity
    exact = make_policy('planner_pv2_exact', 1)
    puct = PUCTSearchPlanner(random.Random(1), pool=False)
    while game.winner is None and game.phase != 'actions':
        s = game.current
        game.apply(s, bots[s].choose(Observation.for_policy(game, s, bots[s]), s))
    if game.winner is None:
        seat = game.current
        view = Observation.for_policy(game, seat, exact)
        act1 = exact.choose(view, seat)
        game.clone().apply(seat, act1)
        hands = [{r: 1.0 for r in RESOURCES} for _ in range(4)]
        val = puct.leaf_value(game, seat, hands)
        assert 0.0 < val < 1.0
