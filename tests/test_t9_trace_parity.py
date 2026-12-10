"""T9 decision parity with the pre-#99 planner arithmetic.

PR #99 unrolled several builtin ``sum()`` calls in the planner leaf (geometry, production,
hand, discard count, ports) into ``+`` chains. Since Python 3.12 builtin ``sum()`` of floats
is compensated (Neumaier), so the chains drift in the last bit. One such bit turned the served
T9 policy's lumber discard into brick (seed 2690003, turn 40, decision 203) and moved its
16-game trace from 6eae37ea... (docs/AI_POLICIES.md row 9) to f1226037....

The first tests are weight-free and numpy-free (they run in CI); the trace test needs the
local T9 and Tiles weights and numpy and is skipped without them.
"""
import hashlib
import heapq
import json
import math
import random

import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import Game, Resource
from catan_ai.experiments import source_files
from catan_ai.observation import Observation
from catan_ai.parameter_planner import DEFAULT, SERVED_CHECKPOINT
from catan_ai.planner import WEIGHTS

T9 = 'planner_pv2_tiles_va_t9'
ROW9_TRACE = '6eae37ea1ed0312d164fc3c5df72a7c511dd319506c437426bda69cfe5b19bdf'


def _bind(tmp_path, monkeypatch, weights):
    path = tmp_path / 'planner_parameter.json'
    path.write_text(json.dumps({'schema': 1, 'weights': weights, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


# ------------------------------------------------ pre-#99 reference arithmetic (0f15fce)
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
            val = (6 - abs(7 - tile.number)) * WEIGHTS[tile.resource]
            for v in tile.vertices:
                vprod[v] += val
    sites = []
    for vertex, distance_to in distance.items():
        if vertex in occupied or any(n in occupied for n in board.neighbors[vertex]):
            continue
        sites.append((5 + .3 * vprod[vertex]) / (1 + distance_to))
    sites.sort(reverse=True)
    return sum(value * weight for value, weight in zip(sites, (1, .4, .15)))


def _ref_value(planner, game, seat):
    player = game.players[seat]
    if player.points >= 10:
        return 100000.
    w = planner.weights
    income = (planner._income_readonly(game, seat) if hasattr(planner, '_income_readonly')
              else planner._income(game, seat))
    production = sum(WEIGHTS[r] * (n + w[7] * math.sqrt(n)) for r, n in income.items())
    hand = sum(WEIGHTS[r] * (1.6 * min(n, 3) + .45 * max(n - 3, 0)) for r, n in player.resources.items())
    discard = .5 * max(sum(player.resources.values()) - 7, 0)
    ports = sum((income[r] - 5) * (4 / game.trade_rate(seat, r) - 1) for r in Resource if income[r] > 5)
    development = sum(6 if card == 'victory_point' else 3 for card, _ in player.development)
    return (w[0] * player.points + w[1] * production + w[2] * hand - discard
            + w[3] * _ref_geometry(game, seat) + w[4] * ports + w[5] * development)


def _states(seeds=(3, 17, 41), steps=320, every=7):
    """Seeded mid-game states, with fractional (belief-like) opponent hands mixed in."""
    rng = random.Random(2690003)
    out = []
    for seed in seeds:
        game = Game.new(['a', 'b', 'c', 'd'], seed)
        bots = [make_policy('planner_offer_accept', seed * 13 + s + 1) for s in range(4)]
        for step in range(steps):
            if game.winner is not None:
                break
            seat = game.current
            if step % every == 0 and game.phase in ('actions', 'roll'):
                out.append(game.clone())
                fuzzed = game.clone()
                for p in fuzzed.players:
                    p.resources = {r: rng.choice((0, 1, 2, 3, 4, 5)) + rng.random() * rng.choice((0, 1))
                                   for r in Resource}
                out.append(fuzzed)
            game.apply(seat, bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat))
    return out


def test_geometry_is_bitwise_the_reference_sum(tmp_path, monkeypatch):
    _bind(tmp_path, monkeypatch, DEFAULT)
    planner = make_policy('planner_parameter', 0)
    states = _states()
    assert len(states) >= 40
    for game in states:
        for seat in range(4):
            assert planner._geometry(game, seat) == _ref_geometry(game, seat)


def test_seed_2690003_sites_show_the_drift():
    # Seat 0's top three sites at the seed-2690003 discard: 7.85, 3.625, 2.92.
    assert sum(v * w for v, w in zip((7.85, 3.625, 2.92), (1, .4, .15))) == 9.738
    assert 7.85 * 1 + 3.625 * .4 + 2.92 * .15 == 9.738000000000001  # the #99 ``+`` chain


@pytest.mark.parametrize('policy', ['planner_parameter', 'planner_offer_accept'])
def test_leaf_value_is_bitwise_the_reference(tmp_path, monkeypatch, policy):
    _bind(tmp_path, monkeypatch, DEFAULT)
    planner = make_policy(policy, 0)
    states = _states()
    for scoring in (False, True):
        if hasattr(planner, '_scoring'):
            planner._scoring = scoring
        for game in states:
            for seat in range(4):
                assert planner._value(game, seat) == _ref_value(planner, game, seat)
    if hasattr(planner, '_scoring'):
        planner._scoring = False


def test_hand_parts_rebuild_seat_value_bitwise(tmp_path, monkeypatch):
    _bind(tmp_path, monkeypatch, DEFAULT)
    bot = make_policy('planner_offer_accept', 0)
    bot._scoring = True
    try:
        for game in _states():
            for seat in range(4):
                parts, const = bot._seat_hand_parts(game, seat)
                assert bot._eval_hand_parts(parts, const, game.players[seat].resources) \
                    == bot._seat_value(game, seat)
    finally:
        bot._scoring = False


# ------------------------------------------------ served T9 trace (local weights)
def _t9_ready():
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    root = SERVED_CHECKPOINT.parent
    return all((root / f'{stem}.npz').exists() for stem in ('value_tiles_va_t9', 'value_tiles_v1'))


needs_t9 = pytest.mark.skipif(not _t9_ready(), reason='local T9/Tiles weights and numpy required')


def _bind_served(tmp_path, monkeypatch):
    _bind(tmp_path, monkeypatch, json.loads(SERVED_CHECKPOINT.read_text())['weights'])


def _play(seed, digest=None, stop=None):
    game = Game.new([f'{T9}-{i}' for i in range(4)], seed)
    bots = [make_policy(T9, seed * 17 + i + 1) for i in range(4)]
    n = 0
    while game.winner is None and game.turn < 1000:
        seat = game.current
        action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
        if stop is not None and n == stop:
            return game, seat, action
        if digest is not None:
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
        game.apply(seat, action)
        n += 1
    if digest is not None:
        digest.update(json.dumps([game.winner, game.turn]).encode())
    return game, None, None


@needs_t9
def test_t9_seed_2690003_discards_lumber(tmp_path, monkeypatch):
    _bind_served(tmp_path, monkeypatch)
    game, seat, action = _play(2690003, stop=203)
    assert (game.turn, seat, game.phase) == (40, 0, 'discard')
    assert action == {'type': 'discard', 'resource': 'lumber'}


@needs_t9
def test_t9_trace_matches_row9(tmp_path, monkeypatch):
    """scripts/trace_hash.py --policy planner_pv2_tiles_va_t9 --seed 2690000 --games 16."""
    _bind_served(tmp_path, monkeypatch)
    combined = hashlib.sha256()
    for seed in range(2690000, 2690016):
        digest = hashlib.sha256()
        _play(seed, digest=digest)
        combined.update(digest.digest())
    assert combined.hexdigest() == ROW9_TRACE
