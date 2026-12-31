"""OpenHex-tuned T9 (src/catan_ai/openhex_tuned.py): switch isolation, equality with T9 when every switch is
off, acceptance-weighted offers, expansion, the clone accept head and the hidden-information boundary.

Game tests need NumPy and the local T9 weights (``checkpoints/value_tiles_va_t9.npz``, never committed); the
accept-head tests also need the daddy-o clone (``runs/openhex-clone-v1/daddy-o/clone.npz``, local)."""
from copy import deepcopy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

from catan_ai import openhex_tuned as ot
from catan_ai.engine import Game, Resource

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
B, L, W, G, O = Resource.BRICK, Resource.LUMBER, Resource.WOOL, Resource.GRAIN, Resource.ORE


# ------------------------------------------------------------------------------------------------ pure helpers


def test_acceptance_lookup_follows_the_declared_order():
    table = ot.load_acceptance()
    assert table['1:1']['by_get']['ore']['p'] == ot.acceptance(table, '1:1', Resource.ORE)
    assert ot.acceptance(table, '2:1', 'lumber') == table['2:1']['by_get']['lumber']['p']
    assert ot.acceptance(table, '9:9', Resource.ORE) == table['other']['p']
    cell = dict(table['1+1:1'], by_get={})
    assert ot.acceptance({'1+1:1': cell, 'other': table['other']}, '1+1:1', 'wool') == cell['p']
    # the fit: 2:1 and 1+1:1 execute far more often than 1:1 on the ladder
    assert table['2:1']['p'] > 2 * table['1:1']['p'] and table['1+1:1']['p'] > 2 * table['1:1']['p']


def _board_game(seed=3):
    game = Game.new([f'p{s}' for s in range(4)], seed)
    for p in game.players:
        p.settlements, p.cities, p.roads = set(), set(), set()
    return game


def test_road_distances_count_roads_and_respect_blocks():
    game = _board_game()
    nb = game.board.neighbors
    v = 0
    n = nb[v][0]
    game.players[0].settlements = {v}
    game.players[0].roads = {tuple(sorted((v, n)))}
    d = ot.road_distances(game, 0)
    assert d[v] == 0 and d[n] == 0
    for m in nb[n]:
        if m != v:
            assert d[m] == 1
    # an opponent road on (n, m) closes that edge; an opponent building at m stops paths through it
    m = next(x for x in nb[n] if x != v)
    game.players[1].roads = {tuple(sorted((n, m)))}
    assert ot.road_distances(game, 0).get(m, 99) > 1
    game.players[1].roads = set()
    game.players[1].settlements = {m}
    d2 = ot.road_distances(game, 0)
    assert d2[m] == 1 and all(d2.get(k, 99) >= 2 for k in nb[m] if k not in (n,) and k not in d)


def test_race_value_prefers_spots_we_reach_first():
    game = _board_game()
    nb = game.board.neighbors
    v = 0
    n = nb[v][0]
    game.players[0].settlements = {v}
    game.players[0].roads = {tuple(sorted((v, n)))}
    alone = ot.race_value(game, 0)
    assert alone > 0
    # an opponent already touching every spot we could reach makes the race worse, never better
    reach = [k for k, dk in ot.road_distances(game, 0).items() if dk <= ot.MAX_DISTANCE]
    game.players[2].roads = {tuple(sorted((k, nb[k][0]))) for k in reach if nb[k][0] not in (v, n)}
    assert ot.race_value(game, 0) <= alone
    game.players[0].settlements = {v, *range(100, 104)}  # five settlements: no expansion left
    assert ot.race_value(game, 0) == 0.0


# ------------------------------------------------------------------------------------------------ boundary
def _scramble(game, seat, rng):
    """The same public position with the other seats' hidden cards redealt among them and the deck: each hand
    keeps its size and each resource its total (so the bank is unchanged); development cards keep their turns."""
    other = deepcopy(game)
    seats = [s for s in range(len(other.players)) if s != seat]
    pool = [r for s in seats for r, n in other.players[s].resources.items() for _ in range(n)]
    rng.shuffle(pool)
    for s in seats:
        n = sum(other.players[s].resources.values())
        hand = dict.fromkeys(Resource, 0)
        for r in pool[:n]:
            hand[r] += 1
        pool = pool[n:]
        other.players[s].resources = hand
    cards = [c for s in seats for c, _ in other.players[s].development if c != 'victory_point'] + [
        c for c in other.deck if c != 'victory_point']
    rng.shuffle(cards)
    for s in seats:
        dev = []
        for card, turn in other.players[s].development:
            dev.append((card, turn) if card == 'victory_point' else (cards.pop(), turn))
        other.players[s].development = dev
    other.deck = [c if c == 'victory_point' else cards.pop() for c in other.deck]
    return other
