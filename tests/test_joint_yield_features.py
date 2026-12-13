from pathlib import Path
import sys
from unittest.mock import Mock
import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
torch = pytest.importorskip("torch")
from catan_ai.engine import Game, RESOURCES  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.unified_graph_features import graph_features, PLAYER_START  # noqa: E402
from scripts.joint_yield_features import Production  # noqa: E402
from scripts.t13_policy_data import board_layout  # noqa: E402


def graphs(game):
    return torch.tensor([graph_features(Observation.from_game(game, s)) for s in range(4)])


@pytest.mark.parametrize("seed", [5, 91, 172])
def test_engine_claims_on_all_rolls_and_seats(seed):
    g = Game.new(list("abcd"), seed)
    for i, p in enumerate(g.players):
        p.cities.add(i)
        p.settlements.update([15 + i, 28 + i])
    g.robber_tile = next(i for i, t in enumerate(g.board.tiles) if t.number and set(t.vertices) & set(g.occupied()))
    x = graphs(g)
    module = Production(board_layout())
    actual = module(x)
    truth = torch.zeros(4, 11)
    for a in range(1, 7):
        for b in range(1, 7):
            if a + b == 7:
                continue
            for blocked in (True, False):
                child = g.clone()
                child.record_events = True
                child.rng = Mock()
                child.rng.randint.side_effect = [a, b]
                if not blocked:
                    child.robber_tile = next(i for i, t in enumerate(g.board.tiles) if not t.number)
                child._roll()
                cards = torch.tensor([child._last_roll_claims[r] for r in RESOURCES]).T
                if blocked:
                    active = cards
                    truth[:, :5] += cards
                    truth[:, 10] += cards.sum(1) > 0
                else:
                    truth[:, 5:10] += cards - active
    assert truth[:, 5:10].sum() > 0
    for seat in range(4):
        torch.testing.assert_close(actual[seat], truth.roll(-seat, 0) / 36)
    x[:, PLAYER_START:] = float("nan")
    torch.testing.assert_close(module(x), actual)
    with pytest.raises(ValueError):
        module(x.double())
