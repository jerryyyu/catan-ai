from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_polished as screen, joint_rank  # noqa: E402


@pytest.mark.parametrize('prior, context, root, expected', [
    (None, None, object(), 'legacy'),
    (None, object(), object(), 'polished'),
    (object(), None, object(), 'polished'),
    (object(), object(), None, 'legacy'),
])
def test_deferred_prior_does_not_disable_polished_critic(monkeypatch, prior, context, root, expected):
    class Probe:
        def __init__(self, rng, model, cfg, read_history):
            self.read_history = read_history

        def _score_sequences(self, *args):
            return ['legacy']

    def driver(client, color, seed, game, factory):
        return SimpleNamespace(bot=factory(seed), bridge=SimpleNamespace(diagnostics=[]))

    monkeypatch.setattr(joint_rank, 'RankedPlanner', Probe)
    monkeypatch.setattr(screen.field, 'timed_driver', driver)
    monkeypatch.setattr(screen.field, 'reader', lambda *a, **k: lambda: (None, ()))
    monkeypatch.setattr(screen.joint_u158, 'load', lambda _: None)
    monkeypatch.setattr(screen, 'value_model', lambda: None)
    monkeypatch.setattr(screen, 'score', lambda *a: ['polished'])
    result = screen.build(158, client=None, color='red', seed=16, arg=screen.STEM)
    result.bot.prior, result.bot.context = prior, context
    assert result.bot._score_sequences(None, 0, [], root) == [expected]
    assert bool(result.bridge.diagnostics) == (expected == 'polished')
