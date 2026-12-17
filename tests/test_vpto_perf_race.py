"""Differential checks using only public road and building data."""

from concurrent.futures import ThreadPoolExecutor
import random
from types import SimpleNamespace

import pytest

from catan_ai import openhex_tuned as oh
from catan_ai.engine import Game
from scripts import vpto_perf_race as race


def test_public_races():
    rng = random.Random(244)
    for seed in range(12):
        board = Game.new(list("abcd"), seed).board
        edges = list(board.edges)
        vertices = list(range(len(board.neighbors)))
        for _ in range(20):
            rng.shuffle(edges)
            rng.shuffle(vertices)
            players = []
            for i in range(4):
                n = rng.randrange(6)
                start = 9 * i
                players.append(
                    SimpleNamespace(
                        settlements=set(vertices[start : start + n]),
                        cities=set(vertices[start + 5 : start + 5 + rng.randrange(5)]),
                        roads=set(edges[15 * i : 15 * i + rng.randrange(16)]),
                    )
                )
            state = SimpleNamespace(board=board, players=players)
            for seat in range(4):
                assert race.score(state, seat).hex() == oh.race_value(state, seat).hex()


def test_blocked_endpoint_and_rival_restart():
    game = Game.new(list("abcd"), 5)
    a, b = game.board.edges[0]
    c = next(v for v in game.board.neighbors[b] if v != a)
    game.players[0].roads = {(a, b)}
    game.players[1].roads = {(b, c)}
    for owner in range(4):
        game.players[owner].cities.add(b)
        for seat in range(4):
            assert race.score(game, seat).hex() == oh.race_value(game, seat).hex()
        game.players[owner].cities.clear()


def test_scoped_check(monkeypatch):
    game = Game.new(list("abcd"), 4)
    original = oh.race_value
    with race.fast_race():
        assert oh.race_value is race.score
        with pytest.raises(RuntimeError), race.fast_race():
            pass
    assert oh.race_value is original
    with ThreadPoolExecutor(1) as pool:
        with pytest.raises(RuntimeError):
            pool.submit(race.fast_race().__enter__).result()
    monkeypatch.setattr(race, "score", lambda s, k: -1.0)
    with pytest.raises(ValueError, match="mismatch"), race.fast_race(verify=True):
        oh.race_value(game, 0)
    assert oh.race_value is original
