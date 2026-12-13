"""Pinned diagnostic fixtures, never count their outcomes toward a strength gate."""
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip('torch')
from catan_ai import hybrid_serving as serving  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts import joint_native_critic as native  # noqa: E402


def test_unverified_weights(monkeypatch):
    native.critic.cache_clear()
    monkeypatch.setattr(native, 'sha256', lambda path: 'different')
    with pytest.raises(ValueError, match='unverified'):
        native.critic()


@pytest.mark.parametrize('candidate', [False, True])
def test_native_game(candidate):
    if not all((ROOT / path).exists() for path in (
            'runs/polished.npz', 'runs/u500.npz', 'checkpoints/u158.npz',
            'checkpoints/value_tiles_va_t12s.npz')):
        pytest.skip('needs release and #305 artifacts')
    seed = 172
    game = Game.new(list('abcd'), seed)
    audit = []
    seats = [native.NativeCritic(seed*17+i+1, use_polish=candidate and i == 0,
                                 audit=audit if not candidate else None) for i in range(4)]
    controls = [serving.make_hybrid(serving.PRIMARY, random.Random(seed*17+i+1)) for i in range(4)]
    for step in range(5000):
        seat = game.current
        view = Observation.for_policy(game, seat, seats[seat])
        action = seats[seat].choose(view, seat)
        if not candidate or seat != 0:
            assert action == controls[seat].choose(view, seat), (step, seat)
        game.apply(seat, action)
        if game.winner is not None:
            break
    assert game.winner is not None and all(bot.calls for bot in seats)
    if not candidate:
        assert len(audit) == sum(bot.calls for bot in seats)
        for label, rows in zip(('plans', 'first moves'), zip(*audit, strict=True), strict=True):
            print('raw', label, len(rows), 'different from T12s', sum(a != b for a, b, _ in rows),
                  'changed by setup feature', sum(b != c for _, b, c in rows))
