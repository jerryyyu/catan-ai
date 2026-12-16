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
        assert cls.choose is stack.NativeSetup.choose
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
        from tools.openhex.decide_counted import CountedPolicy
        with stack.observe_game() as reports:
            wrapped = CountedPolicy(bot, lambda: [])
            action = wrapped.choose(obs, g.current)
        assert reports == [stack.runtime(role, fast)]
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

    def pin(name):
        return json.loads((stack.vs.ROOT / f'checkpoints/{name}.meta.json').read_text())['npz_sha256']

    def report(role, fast):
        fn = 'forward_global_f32' if fast else 'forward_f32'
        names = ['scripts.vpto_perf_stack.NativeSetup', 'scripts.vpto_perf_picker.LazyPicker'] if fast else ['stock']
        if fast and role == 'vpto':
            names.append('scripts.vpto_perf.OfferMixin')
        return dict(role=role, mro=names, offline_stack=role + '-lazy-global-native-setup-v2' if fast else None,
                    tiles_kernel='accelerate', setup_kernel='accelerate', tiles_dtype='float32',
                    setup_dtype='float32', joint=pin('u158'), setup=[pin('value_tiles_va_p1'), fn],
                    value=[pin('value-t15c'), fn])

    bindings = {tag: {role: report(role, tag == 'fast') for role in ('vp', 'vpto')}
                for tag in ('base', 'fast')}
    limits = ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')
    records = [dict(field='screen', head='test', bindings=bindings, backend='cython', workers=1,
                    threads=dict.fromkeys(limits, '1'), native_setup={'schema': 'fast-encode-build-v1'})]
    for i in range(4):
        game = dict(seed=21500000, rotation=i, healthy=True, rejected=[0]*4, bridge_errors=[0]*4)
        records.append({tag: dict(wall=seconds, game=game, replay='same',
                             observed=[[report(r, tag == 'fast') for r in ('vpto', 'vp', 'vp', 'vp')]])
                        for tag, seconds in [('base', 2.), ('fast', 1.)]})

    def read():
        (tmp_path / 'pairs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
        return summary(tmp_path)

    with pytest.raises(ValueError, match='incomplete'):
        read()
    records.append({'matched': 4})
    records[0]['workers'] = 2
    with pytest.raises(ValueError, match='runtime'):
        read()
    records[0]['workers'] = 1
    bindings['fast']['vp']['joint'] = 'different'
    with pytest.raises(ValueError, match='wrong checkpoint'):
        read()
    bindings['fast']['vp']['joint'] = pin('u158')
    assert read()['speedup'] == 2.
    assert read()['paired_interval'] is None
    from copy import deepcopy
    original = deepcopy(records)
    records[0]['screen_seeds'] = 8
    records.pop()
    for _board in range(1, 8):
        records.extend(deepcopy(original[1:5]))
    for i, pair in enumerate(records[1:]):
        board, rotation = divmod(i, 4)
        pair['order'] = ['base', 'fast'] if (board + rotation) % 2 == 0 else ['fast', 'base']
        for tag in pair['order']:
            pair[tag]['game']['seed'] = 21500000 + board
        # Within each board, base totals 8 and fast totals 4. A rotation-level
        # resample incorrectly reports uncertainty despite identical board sums.
        pair['base']['wall'] = [1., 1., 1., 5.][rotation]
    records.append({'matched': 32})
    result = read()
    assert result['units'] == 8 and result['games'] == 32 and result['paired_interval'] == [2., 2.]
    records[5]['order'].reverse()
    with pytest.raises(ValueError, match='arm order'):
        read()
    records[5]['order'].reverse()
    records[5]['base']['wall'] = float('nan')
    with pytest.raises(ValueError, match='elapsed'):
        read()
    records[5]['base']['wall'] = 1.
    records[5] = deepcopy(records[1])
    with pytest.raises(ValueError, match='rotation'):
        read()
    records = original
    reports = records[1]['fast']['observed'][0]
    reports[1] = report('vp', False)
    with pytest.raises(ValueError, match='planner identity'):
        read()
    reports[1] = report('vp', True)
    reports[1]['setup'][1] = 'forward_f32'
    with pytest.raises(ValueError, match='planner identity'):
        read()
    reports[1] = report('vp', True)
    reports.pop()
    with pytest.raises(ValueError, match='game seats'):
        read()
    reports.append(report('vp', True))
    records[1]['fast']['replay'] = 'changed'
    with pytest.raises(ValueError, match='parity'):
        read()


def test_stock_game_factory_after_fast_preflight(monkeypatch):
    import os
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts.vpto_perf_identity import check_seats
    if os.getenv('CATAN_TILES_ACCEL') != '1' or not (stack.vs.ROOT / 'checkpoints/value-t15c.npz').exists():
        pytest.skip('needs integrated compact native build and local exports')
    if not hasattr(pytest.importorskip('catan_ai._tiles_accel'), 'forward_global_f32'):
        pytest.skip('requires #489')
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    expected = stack.runtime('vpto', True)
    original = stack.planner

    def changed(role, seed, fast):
        return original(role, seed, fast and seed == 0)

    monkeypatch.setattr(stack, 'planner', changed)
    client = SimpleNamespace(enable_events=lambda: None)
    game = Game.new(list('abcd'), 173)
    with stack.observe_game() as reports:
        driver = stack.vpto(client=client, color='red', seed=11, arg=stack.STEM)
        assert not reports
        bot = driver.bridge.policy_for(driver.game_id)
        obs = Observation.for_policy(game, game.current, bot.inner)
        assert bot.choose(obs, game.current) in obs.legal_actions(game.current)
    assert len(reports) == 1 and reports[0]['offline_stack'] is None
    game_row = {'seats': ['ours', 'gs', 'gs', 'gs']}
    item = dict(games=[game_row] * 4, observed=[reports] * 4)
    with pytest.raises(ValueError, match='planner identity'):
        check_seats(item, True, {'fast': {'vpto': expected}})


@pytest.mark.parametrize('role', ['vp', 'vpto'])
def test_native_setup_both_rounds(role, monkeypatch):
    """Each seat owns its cache. Compare both rounds, including consecutive snake picks."""
    import os
    from catan_ai.engine import Game
    from catan_ai.observation import Observation

    if os.getenv('CATAN_TILES_ACCEL') != '1' or not (stack.vs.ROOT / 'checkpoints/value-t15c.npz').exists():
        pytest.skip('requires native stack and local weights')
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    game = Game.new(list('abcd'), 173)
    pairs = [[stack.planner(role, 173 + i, fast) for fast in (False, True)] for i in range(4)]
    count = 0
    while game.phase.startswith('setup'):
        seat = game.current
        stock, candidate = pairs[seat]
        a = stock.choose(Observation.for_policy(game, seat, stock), seat)
        b = candidate.choose(Observation.for_policy(game, seat, candidate), seat)
        assert a == b and b in game.legal_actions(seat)
        assert stock.vplace_stats == candidate.vplace_stats
        assert stock.rng.getstate() == candidate.rng.getstate()
        assert not hasattr(stock, '_offline_setup_cache')
        game.apply(seat, a)
        count += 1
    assert count == 16
    assert len({id(bot._offline_setup_cache) for _, bot in pairs}) == 4
