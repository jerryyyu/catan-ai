"""Full root labels without changing the ordinary fast planner."""
from types import SimpleNamespace

from scripts import vpto_perf_record_priors as record


def test_prior_once_per_root(monkeypatch):
    calls = []

    class Base:
        context = prior = None

        def scores(self, view, moves, root):
            calls.append((view, moves, root))
            return [0.9, 0.1]

        def _argmax(self, scored):
            return scored, self.prior

        def admission_identity(self):
            return {'base': True}

    monkeypatch.setattr(record, 'make_fast_planner', lambda arg, rng: Base())
    bot = record.make_record_planner('test', None)
    assert bot.admission_identity() == {'base': True, 'offline_record_prior': 'full-v1'}
    assert bot._argmax(1) == (1, None)
    bot.context = SimpleNamespace(actions=['a', 'b'])
    expected = (bot.context.actions, [0.9, 0.1])
    assert bot._argmax(2) == (2, expected)
    assert bot._argmax(3) == (3, expected)
    assert calls == [(bot.context, bot.context.actions, True)]
    assert Base()._argmax(4) == (4, None)


def test_native_recording_matches_stock():
    """Run under cython_run with the bound float32 arena and local R19 exports."""
    import json
    import os
    import random

    import pytest

    if os.environ.get('CATAN_ARENA_TILES_DTYPE') != 'float32' or os.environ.get('CATAN_ENGINE') != 'cython':
        pytest.skip('requires the native float32 replay environment')

    from test_search_record import DECL, _game
    from scripts import value_swap_seat as vs
    from scripts.search_head import build_menus

    def make(seed, i, fast):
        rng = random.Random(seed * 17 + i + 1)
        stem = 'checkpoints/value-t16v3'
        if fast:
            return record.make_record_planner(stem, rng)
        return vs.make_planner(stem, rng, base=vs.FACTORY_BASES['make_r16_vp_to_v3_seat'])

    options = json.loads(DECL.read_text())['search_record']
    options.pop('compresslevel')
    for seed, turns in [(31, 40), (7, 1000)]:
        trace, stock = _game(seed, make, True, False, max_turns=turns, **options)
        other, fast = _game(seed, make, True, True, max_turns=turns, **options)
        assert trace == other
        a, b = stock.payload(), fast.payload()
        assert a.keys() == b.keys() and a['lines'] == b['lines']
        for key in a.keys() - {'lines'}:
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
            assert a[key].tobytes() == b[key].tobytes(), key
        left, right = build_menus(a, 1.), build_menus(b, 1.)
        for field in left.FIELDS:
            assert getattr(left, field).tobytes() == getattr(right, field).tobytes(), field
