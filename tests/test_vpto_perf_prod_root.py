import pytest

from catan_ai.engine import Game
from scripts import vpto_perf_prod_root as root


def test_sibling_scope_and_descendants():
    game = Game.new(list('ABCD'), 123)
    seat = game.current
    moves = game.legal_actions(seat)
    counts = [0, 0]
    fast = root._siblings(True, counts)
    assert fast(game, seat, []) == (game, False)
    for first in moves[:3]:
        state, bought = fast(game.clone(), seat, [first])
        assert not bought
        second = state.legal_actions(seat)[0]
        assert fast(game.clone(), seat, [first, first]) is None
        assert fast(game.clone(), seat, [first, second])[0].setup_index == 1
    assert fast(game.clone(), seat, [second]) is None
    assert counts == [1, 9]
    with pytest.raises(RuntimeError, match='different sibling'):
        fast(state, seat, [second])
    assert root._siblings(True, counts)(state.clone(), seat, [second])


def test_purchase_and_install():
    game = Game.new(list('ABCD'), 123)
    game.phase = 'actions'
    game.deck.clear()
    seat = game.current
    counts = [0, 0]
    fast = root._siblings(True, counts)
    move = {'type': 'buy_development'}
    assert fast(game, seat, [move]) is None
    hand = game.players[seat].resources
    for key in hand:
        hand[key] = 1
    assert fast(game, seat, [move]) == (game, True)
    assert counts == [0, 0]
    bot = object.__new__(root.LeanPlanner)
    root.install(bot)
    with pytest.raises(ValueError):
        root.install(bot)
    assert root.oh._replay is root._replay


def test_private_scoring_matches_original_across_roots():
    original = object.__new__(root.LeanPlanner)
    candidate = object.__new__(root.LeanPlanner)
    seen = []

    def logits(rows):
        seen.append([tuple(row) for row in rows])
        return list(range(len(rows)))

    def run(bot, game, seat, seqs):
        result = bot._score_sequences(None, seat, seqs, game)
        return [(seq, value, w.phase, w.pending_setup_vertex) for seq, value, w in result]

    original._logits = candidate._logits = logits
    counts = root.install(candidate, verify=True)
    for seed in (77, 88):
        game = Game.new(list('ABCD'), seed)
        seat = game.current
        first, second = game.legal_actions(seat)[:2]
        seqs = [[], [first], [second], [first, second]]
        assert run(original, game, seat, seqs) == run(candidate, game, seat, seqs)
        assert seen[-2] == seen[-1]
        assert game.pending_setup_vertex is None
    assert counts == [2, 4]
    assert '_score_sequences' not in vars(original)


def test_private_binding_releases_native_owner_without_cyclic_gc():
    import weakref

    bot = object.__new__(root.LeanPlanner)
    import sys
    if sys.implementation.name != "cpython":
        pytest.skip("prompt release by reference counting is specific to CPython")
    owner = weakref.ref(bot)
    root.install(bot)
    del bot
    assert owner() is None
