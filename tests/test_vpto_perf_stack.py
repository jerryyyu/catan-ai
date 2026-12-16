"""Keep pinned and exploratory seats isolated in the same Python worker."""
from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
from scripts import vpto_perf_stack as stack
from scripts.vpto_perf import OfferMixin


def test_per_net_dispatch_leaves_cache_unchanged():
    native = SimpleNamespace(HAS_ACCELERATE=True, forward_f32=object(), forward_global_f32=object())
    net = SimpleNamespace(dtype_name='float32', _native_engine=object(), _native_mod=native)
    fast = stack.compact(net)
    assert fast is not net and net._native_mod is native
    assert fast._native_mod.forward_f32 is native.forward_global_f32
    assert native.forward_f32 is not native.forward_global_f32
    native.HAS_ACCELERATE = False
    with pytest.raises(ValueError):
        stack.compact(net)
    net.dtype_name = 'float64'
    with pytest.raises(ValueError):
        stack.compact(net)


def test_comparator_does_not_gain_trade_offers():
    from catan_ai.devcard_planner import DevCardMixin
    from scripts.value_placement import ValuePlacementMixin

    class Base(ValuePlacementMixin, DevCardMixin, stack.ServingPlanner):
        pass

    vp = stack.stack_class(Base, 'vp')
    vpto = stack.stack_class(Base, 'vpto')
    assert not issubclass(vp, OfferMixin)
    assert issubclass(vpto, OfferMixin)
    for cls in (vp, vpto):
        assert cls.choose is ValuePlacementMixin.choose
        assert cls._pick is DevCardMixin._pick
        assert cls.mro().index(DevCardMixin) < cls.mro().index(stack.LazyPicker) < cls.mro().index(stack.ServingPlanner)
    assert len({stack.spec(role, fast) for role in stack.FACTORIES for fast in (True, False)}) == 4


@pytest.mark.parametrize('role', ['vp', 'vpto'])
def test_compact_seat_legality_and_privacy(role, monkeypatch):
    import os
    import random
    from catan_ai.engine import Game, RESOURCES
    from catan_ai.observation import Observation

    if os.getenv('CATAN_TILES_ACCEL') != '1' or not (stack.vs.ROOT / 'checkpoints/value-t15c.npz').exists():
        pytest.skip('needs integrated compact native build and local exports')
    native = pytest.importorskip('catan_ai._tiles_accel')
    if not hasattr(native, 'forward_global_f32'):
        pytest.skip('requires #489')
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    game = Game.new(list('abcd'), 173)

    def choose(g, fast):
        bot = stack.planner(role, 173, fast)
        obs = Observation.for_policy(g, g.current, bot)
        action = bot.choose(obs, g.current)
        assert action in obs.legal_actions(g.current)
        return action

    def check(g):
        expected = choose(g, False)
        assert expected == choose(g, True)
        hidden = g.clone()
        random.Random(7).shuffle(hidden.deck)
        assert hidden.deck != g.deck
        for i, p in enumerate(hidden.players):
            if i != g.current and g.phase == 'actions':
                p.resources = {r: 5 if r == RESOURCES[1] else 0 for r in RESOURCES}
                p.development = [('monopoly', 1)]
        assert expected == choose(hidden, True)

    check(game)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase, game.rolled = 'actions', 6
    for i, p in enumerate(game.players):
        if i != game.current:
            p.resources = {r: 5 if r == RESOURCES[2] else 0 for r in RESOURCES}
            p.development = [('knight', 1)]
        else:
            p.resources = dict.fromkeys(RESOURCES, 2)
    check(game)


def test_reject_incomplete_and_divergent_screen(tmp_path):
    import json
    from scripts.vpto_perf_summary import summary

    records = [{'field': 'screen', 'head': 'test'}]
    for i in range(4):
        game = dict(seed=21500000, rotation=i)
        records.append({tag: dict(wall=seconds, game=game, replay='same')
                        for tag, seconds in [('base', 2.), ('fast', 1.)]})

    def read():
        (tmp_path / 'pairs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
        return summary(tmp_path)

    with pytest.raises(ValueError, match='incomplete'):
        read()
    records.append({'matched': 4})
    assert read()['speedup'] == 2.
    records[1]['fast']['replay'] = 'changed'
    with pytest.raises(ValueError, match='parity'):
        read()
