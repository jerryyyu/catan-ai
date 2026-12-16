import random

import pytest

pytest.importorskip('torch')
from catan_ai.engine import Game, RESOURCES
from catan_ai.observation import Observation
from scripts import vpto_perf_query as query, vpto_perf_stack as stack
from scripts.vpto_perf_identity import check_seats


def test_paired_query(monkeypatch):
    import os
    if os.getenv('CATAN_TILES_ACCEL') != '1' or not (stack.vs.ROOT / 'checkpoints/value-t15c.npz').exists():
        pytest.skip('needs integrated native build and local exports')
    native = pytest.importorskip('catan_ai._tiles_accel')
    if not hasattr(native, 'forward_query_f32') or not native.HAS_ACCELERATE:
        pytest.skip('requires Apple Silicon #502')
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    from scripts.vpto_perf_rotation import RotationCache
    cache = RotationCache(173)
    with cache.active(173):
        exercise()
    assert cache.rows and not cache.hits
    rows = cache.rows
    with cache.active(173):
        exercise()
    assert cache.hits == rows and cache.rows == 2 * rows


def exercise():
    roles = ['vpto', 'vp', 'vp', 'vp']
    pairs = [[query.planner(role, 173 + i, fast) for fast in (False, True)] for i, role in enumerate(roles)]
    g = Game.new(list('abcd'), 173)
    while g.phase.startswith('setup'):
        s = g.current
        a, b = pairs[s]
        move = a.choose(Observation.for_policy(g, s, a), s)
        assert b.choose(Observation.for_policy(g, s, b), s) == move
        assert a.rng.getstate() == b.rng.getstate() and move in g.legal_actions(s)
        g.apply(s, move)
    meta = {tag: {r: query.runtime(r, tag == 'fast') for r in set(roles)} for tag in ('base', 'fast')}
    for fast in (False, True):
        item = dict(game={}, observed=[[stack.observed_identity(pair[fast]) for pair in pairs]])
        check_seats(item, fast, meta, reuse=True)
        with pytest.raises(ValueError):
            check_seats(item, not fast, meta, reuse=True)
    g.phase, g.rolled = 'actions', 6
    for i, player in enumerate(g.players):
        if i != g.current:
            player.resources = {r: 3 if r == RESOURCES[1] else 0 for r in RESOURCES}
            player.development = [('knight', 1)]
        else:
            player.resources = dict.fromkeys(RESOURCES, 2)
    a, b = pairs[g.current]
    action = a.choose(Observation.for_policy(g, g.current, a), g.current)
    assert action in g.legal_actions(g.current)
    for i, player in enumerate(g.players):
        if i != g.current:
            player.resources = {r: 3 if r == RESOURCES[2] else 0 for r in RESOURCES}
            player.development = [('monopoly', 1)]
    random.Random(3).shuffle(g.deck)
    assert b.choose(Observation.for_policy(g, g.current, b), g.current) == action
    assert a.rng.getstate() == b.rng.getstate()


def test_scoping():
    from types import SimpleNamespace
    import numpy as np
    from scripts.vpto_perf_rotation import RotationCache
    cache = RotationCache(1)
    net = SimpleNamespace(meta={'npz_sha256': 'one'}, dtype_name='float32',
                          _native_mod=SimpleNamespace(forward_f32=object()), logits=lambda x: x[:, 0].copy())
    x = np.ones((3, 1324), dtype='float32')
    with cache.active(1):
        cache.evaluate(0, net, x)[0] = 5
        cache.evaluate(0, net, x)
        assert cache.hits == 0
    with pytest.raises(ValueError), cache.active(2):
        pass
    with cache.active(1):
        assert cache.evaluate(0, net, x)[0] == 1
        cache.evaluate(1, net, x)
        cache.evaluate(0, net, x[:2])
        cache.evaluate(0, net, x * 2)
        net.meta['npz_sha256'] = 'two'
        cache.evaluate(0, net, x)
        assert cache.hits == 3


def test_failed_game_budget_and_kernel_isolation():
    from types import SimpleNamespace
    import numpy as np
    from scripts.vpto_perf_rotation import RotationCache
    x = np.zeros((1, 1324), dtype='float32')
    net = SimpleNamespace(meta={'npz_sha256': 'one'}, dtype_name='float32',
                          _native_mod=SimpleNamespace(forward_f32=object()), logits=lambda rows: rows[:, 0])
    cache = RotationCache(3, limit=x.nbytes + 4)
    with pytest.raises(RuntimeError), cache.active(3):
        cache.evaluate(0, net, x)
        raise RuntimeError('aborted')
    assert not cache.entries and cache.size == cache.rows == 0
    with cache.active(3):
        cache.evaluate(0, net, x)
        cache.evaluate(0, net, x + 1)
    assert len(cache.entries) == 1
    with cache.active(3):
        net._native_mod.forward_f32 = object()
        cache.evaluate(0, net, x)
    assert not cache.hits
    with pytest.raises(ValueError, match='inactive'):
        cache.evaluate(0, net, x)


def test_interleaved_rotations(monkeypatch):
    from scripts import vpto_perf_bench as bench
    from scripts.vpto_perf_rotation import _current
    calls = []

    def play(screen, rotation, fast):
        calls.append(_current.get())
        return {}

    monkeypatch.setattr(bench, 'screen', play)
    cache = None
    for board in (1, 2):
        for rotation in range(4):
            for arm in (False, True) if rotation % 2 else (True, False):
                _, cache = query.measure({'smoke': {'seed': board}}, rotation, arm, cache)
                assert bool(calls[-1]) == arm and _current.get() is None
        assert cache is None
    assert calls[0] is calls[3] and calls[0] is not calls[8]
