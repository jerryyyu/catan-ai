from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
from scripts import vpto_perf_record as rec  # noqa: E402


class Stub:
    enabled = ranking = True
    model = SimpleNamespace(training=False)
    cfg = {'width': 2}

    def _pick(self, view, seat, fixed=True):
        return self.run(view)

    def _beam_scores(self, obs, moves):
        return 'unmodified'


class Picker(rec._RecordReuse, Stub):
    pass


def test_full_prior_even_when_beam_irrelevant(monkeypatch):
    calls = []

    def score(model, context, moves, *, root_cache):
        calls.append((context.setup_index, root_cache))
        return [-1.] * len(moves)

    monkeypatch.setattr(rec, 'model_scores', score)
    bot = Picker()
    quiet = [{'type': 'end_turn'}]
    live = [{'type': 'build_road'}]

    def run(view):
        assert bot._prior_scores(view, quiet) == [-1.]
        assert bot._beam_scores(view, quiet) == [0.]
        assert bot._beam_scores(view, live) == [-1.]
        with pytest.raises(ValueError):
            bot._pick(view, 0)

    bot.run = run
    from dataclasses import make_dataclass
    view = make_dataclass('View', ['phase', 'setup_index'])('actions', 8)
    for _ in range(2):
        bot._pick(view, 0)
        assert bot._record_root is None
    assert len(calls) == 4 and all(i == 0 for i, _ in calls)
    assert calls[0][1] is calls[1][1] and calls[0][1] is not calls[2][1]
    assert bot._beam_scores(view, quiet) == 'unmodified'


def test_failure_drops_cache_and_lazy_refused():
    bot = Picker()
    bot.run = lambda view: 1 / 0
    with pytest.raises(ZeroDivisionError):
        bot._pick(None, 0)
    assert bot._record_root is None
    from scripts.vpto_perf_v3 import fast_class
    with pytest.raises(TypeError):
        rec._compose(fast_class(rec.ServingPlanner))
