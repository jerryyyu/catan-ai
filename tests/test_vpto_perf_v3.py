"""The fast encoder-v3 planner's precision binding. Its play is compared with the plain planner in test_layer_stack.py."""
import random

import pytest

pytest.importorskip('numpy')
from scripts import vpto_perf_v3 as fast
from scripts.seats import C02V


def test_fast_planner_binds_the_global_kernel_only_at_float32(monkeypatch):
    """Explicit dtypes (qualification traces): float64 keeps NumPy, float32 binds forward_global_f32; a seat build
    (dtype None) needs the bound float32 arena dtype."""
    pytest.importorskip('torch')
    from catan_ai import arena_tiles as at
    from scripts.joint_rank import ServingPlanner

    class Stub(ServingPlanner):
        VH, read_history = 'to', None

        def __init__(self):
            self.net = type('Serving', (), {'seat_rows': None, 'inner': object()})()
    bound = []
    monkeypatch.setattr(fast, 'make_planner', lambda stem, rng, dtype=None, layers=(): Stub())
    monkeypatch.setattr(fast, 'global_forward', lambda inner: bound.append(inner))
    monkeypatch.delenv(at.ENV, raising=False)
    fast.make_fast_planner(C02V, random.Random(0), 'float64')
    assert bound == []
    fast.make_fast_planner(C02V, random.Random(0), 'float32')
    assert len(bound) == 1
    with pytest.raises(ValueError, match='declared float32 arena dtype'):
        fast.make_fast_planner(C02V, random.Random(0))
