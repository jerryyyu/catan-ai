from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')

from scripts.joint_wide_offers import LEADER_POINTS, Resource, expand, key  # noqa: E402


def test_expansion_preserves_recipients_and_excludes_leaders_repeats_and_multi_requests():
    def player(n, score=2):
        return SimpleNamespace(resources={Resource.ORE: n}, public_points=score)
    game = SimpleNamespace(players=[player(9), player(8, LEADER_POINTS), player(1), player(2)])
    def offer(card):
        return dict(type='offer_trade', give={card: 1}, receive={'ore': 1})
    a, b, c = map(offer, ['brick', 'grain', 'wool'])
    original = [(1., dict(a, recipient=2))]
    moves = [a, b, b, c, dict(c, receive={'ore': 2}), dict(type='end_turn')]
    assert expand(original, moves, {key(c)}, game, 0) == original + [(0., dict(b, recipient=3))]
    game.players[2:] = [player(0), player(0)]
    assert expand(original, moves, set(), game, 0) == original
