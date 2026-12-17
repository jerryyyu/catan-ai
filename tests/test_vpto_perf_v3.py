"""The fast encoder-v3 VP+TO seat (scripts/vpto_perf_v3.py) against the stock v3 seat's own computations.

* offer rows: patched v3 rows equal clone + ``encode_world`` + ``encoding_v3.V3Rows`` byte for byte (float64 and
  float32) on every TO candidate of real planner_offer_accept games, and a trade changes no v3 extension column;
* ranking: ``ranked`` returns ``value_heuristics_r16.to_ranked`` exactly on a v3 serving net (float64 NumPy, float32
  NumPy and, with a native build, the float32 kernel through ``forward_global_f32``);
* privacy: fake opponent hands and development cards injected into the observation, or redealt in the game, leave
  every offer row and the ranking unchanged;
* kernel: ``_tiles_accel_v3.forward_global_f32`` equals ``forward_f32`` byte for byte across batch sizes (the full
  1..2049 sweep with ``CATAN_V3FAST_FULL=1``);
* composition: the lazy picker and the v3 offer mixin sit where #487 puts them.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')

from catan_ai import tiles_value as tv  # noqa: E402
from catan_ai.bots import make_policy  # noqa: E402
from catan_ai.encoding import encode_world  # noqa: E402
from catan_ai.engine import BACKEND, Game, Resource  # noqa: E402
from catan_ai.experiments import source_files  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.parameter_planner import DEFAULT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
import encoding_v3 as e3  # noqa: E402
import tiles_value_v3 as t3  # noqa: E402
from scripts import value_heuristics_r16 as vh  # noqa: E402
from scripts import vpto_perf_v3 as fast  # noqa: E402

FULL = os.environ.get('CATAN_V3FAST_FULL') == '1'
# v2 columns a trade may change (#487): per seat-relative player the resource count and hand (+9:+15), and the bank.
TRADE_COLUMNS = sorted({1196 + 27 * k + j for k in range(4) for j in range(9, 15)} | set(range(1319, 1324)))


@pytest.fixture(autouse=True)
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _walk(seed, turns, every=1):
    """(game, seat, view, bot) at actions-phase decisions of a seeded planner_offer_accept game."""
    game = Game.new(list('abcd'), seed)
    bots = [make_policy('planner_offer_accept', seed * 17 + i + 1) for i in range(4)]
    step = 0
    while game.winner is None and game.turn < turns:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if step % every == 0 and view.phase == 'actions':
            yield game, seat, view, bots[seat]
        game.apply(seat, bots[seat].choose(view, seat))
        step += 1


class Planner:
    """The stock TO arm's planner surface: counted world, offer shapes and ``pv_search``'s ``_logits``."""
    from catan_ai.openhex_tuned import OpenHexTunedPlanner
    from catan_ai.unified_planner import UnifiedPlanner
    _gives = staticmethod(OpenHexTunedPlanner._gives)
    _world = UnifiedPlanner._world

    def __init__(self, net=None):
        self.net = net

    def _logits(self, rows):
        return [float(v) for v in self.net.logits(rows)] if rows else []


def _reference(world, view, actor, cands):
    """The stock path's rows: clone, move the cards, ``encode_world`` from each seat, map with ``V3Rows``."""
    recs = sorted({rec for _, _, rec in cands})
    out = []
    for s in [actor, *recs]:
        rows = [encode_world(world, s)]
        for give, get, rec in cands:
            if s not in (actor, rec):
                continue
            child = world.clone()
            me, other = child.players[actor].resources, child.players[rec].resources
            for r, k in give.items():
                me[r] -= k
                other[r] += k
            me[get] += 1
            other[get] -= 1
            rows.append(encode_world(child, s))
        out.append((s, e3.V3Rows(view, s)(rows)))
    return out


def _fast_rows(world, view, actor, cands):
    return fast.offer_batches(world, actor, cands, lambda s, rows: e3.V3Rows(view, s)(rows))


def _offers(seeds, turns, every):
    for seed in seeds:
        for game, seat, view, bot in _walk(seed, turns, every):
            world = bot._world(view)
            cands = fast.candidates(Planner, world, seat)
            if cands:
                yield game, seat, view, bot, world, cands


def test_patched_v3_offer_rows_equal_clone_and_encode_byte_for_byte():
    offers = rows = 0
    changed = set()
    seeds = range(31, 43) if FULL else range(31, 35)
    for _, seat, view, _, world, cands in _offers(seeds, 200, 1 if FULL else 2):
        got, ref = _fast_rows(world, view, seat, cands), _reference(world, view, seat, cands)
        assert [s for s, _ in got] == [s for s, _ in ref]
        for (_, a), (_, b) in zip(got, ref):
            assert a.dtype == b.dtype == np.float64 and a.shape == b.shape
            assert a.tobytes() == b.tobytes()
            assert a.astype(np.float32).tobytes() == b.astype(np.float32).tobytes()
            # A trade moves only the declared v2 columns and no v3 extension column.
            assert (b[1:, e3.V2_WIDTH:] == b[:1, e3.V2_WIDTH:]).all()
            changed |= set(np.nonzero((b[1:] != b[:1]).any(0))[0].tolist())
            rows += len(a)
        offers += len(cands)
    assert changed and changed <= set(TRADE_COLUMNS)
    print(f'v3 offer-row equivalence: {offers} offers, {rows} rows')
    assert offers >= (20000 if FULL else 2000)


def _random_v3(seed, dtype):
    rng = np.random.default_rng(seed)
    tiles, players, glob = e3.token_index()
    d = tv.D
    shapes = {'tile': (d, len(tiles[0])), 'player': (d, len(players[0])), 'glob': (d, len(glob)),
              'head': (1, d), 'norm': (d,)}
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}.'
        shapes.update({p + k: s for k, s in {'norm1': (d,), 'norm2': (d,), 'self_attn.in_proj': (3 * d, d),
                                             'self_attn.out_proj': (d, d), 'linear1': (256, d),
                                             'linear2': (d, 256)}.items()})
    w = {}
    for key, shape in shapes.items():
        sep = '_' if key.endswith('in_proj') else '.'
        w[key + sep + 'weight'] = rng.normal(1 if len(shape) == 1 else 0, .08, shape)
        w[key + sep + 'bias'] = rng.normal(0, .05, shape[0])
    w['pos'], w['kind'] = rng.normal(0, .02, (24, d)), rng.normal(0, .02, (3, d))
    # Standardize around typical rows so hand columns move the logit.
    mean, sd = np.full(e3.WIDTH, .1), np.full(e3.WIDTH, .2)
    return t3.TilesValueNetV3.from_arrays(w, mean, sd, dtype=dtype)


def _kernel():
    try:
        from catan_ai import _tiles_accel_v3 as kernel
    except ImportError:
        if BACKEND == 'cython':
            pytest.fail('native Cython build must compile _tiles_accel_v3')
        return None
    return kernel


def _nets(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    out = [('float64', _random_v3(7, 'float64')), ('float32', _random_v3(7, 'float32'))]
    kernel = _kernel()
    if kernel is not None:
        stock, quick = _random_v3(7, 'float32'), _random_v3(7, 'float32')
        stock._build_native_engine(kernel)
        quick._build_native_engine(kernel)
        out.append(('native', (stock, fast.global_forward(quick))))
    return out


def test_ranked_equals_the_stock_to_arm_on_v3_nets(monkeypatch):
    nets = _nets(monkeypatch)
    decisions = nonempty = 0
    for _, seat, view, _, _, _ in _offers(range(51, 53), 160, 3):
        for name, net in nets:
            stock_net, fast_net = net if name == 'native' else (net, net)
            stock, quick = Planner(t3.V3ServingNet(stock_net)), Planner(t3.V3ServingNet(fast_net))
            stock.net.bind(view)
            quick.net.bind(view)
            want = vh.to_ranked(stock, view, seat)
            assert fast.ranked(quick, view, seat) == want, name
            nonempty += bool(want)
        decisions += 1
    assert decisions >= 20 and nonempty >= 5


def _inject(view, seat, rng):
    """Fake opponents' hands and development cards straight into the observation (never there in a real one)."""
    players = list(view.players)
    for o in range(4):
        if o == seat:
            continue
        p = players[o]
        hand = {r: rng.randrange(6) for r in Resource}
        cards = tuple(rng.choice(e3.CARDS) for _ in range(p.development_count if hasattr(p, 'development_count')
                                                            else 2))
        fields = {'resources': hand, 'development': cards}
        if hasattr(p, 'development_turns'):
            fields['development_turns'] = tuple(0 for _ in cards)
        players[o] = replace(p, **fields)
    return replace(view, players=tuple(players))


def _redeal(game, seat, rng):
    clone = game.clone(copy_events=True)
    for s in range(4):
        if s == seat:
            continue
        hand = clone.players[s].resources
        cards = [r for r in Resource for _ in range(hand[r])]
        pool = cards + [r for r in Resource for _ in range(2)]
        new = rng.sample(pool, len(cards))
        for r in Resource:
            hand[r] = new.count(r)
        hidden = list(clone.deck) + [c for c, _ in clone.players[s].development]
        rng.shuffle(hidden)
        clone.players[s].development = [(hidden.pop(), t) for _, t in clone.players[s].development]
        clone.deck = hidden
    return clone


def test_offer_rows_and_ranking_read_no_hidden_information(monkeypatch):
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    net = _random_v3(11, 'float64')
    rng = random.Random(5)
    checked = changed = 0
    for game, seat, view, bot, world, cands in _offers(range(61, 64), 180, 3):
        base_rows = _fast_rows(world, view, seat, cands)
        planner = Planner(t3.V3ServingNet(net))
        planner.net.bind(view)
        base_rank = fast.ranked(planner, view, seat)
        hidden = _redeal(game, seat, rng)
        changed += any(hidden.players[o].resources != game.players[o].resources or
                       hidden.players[o].development != game.players[o].development for o in range(4) if o != seat)
        for fake in (_inject(view, seat, rng), Observation.for_policy(hidden, seat, bot),
                     _inject(Observation.for_policy(hidden, seat, bot), seat, rng)):
            w = bot._world(fake)
            got = _fast_rows(w, fake, seat, fast.candidates(Planner, w, seat))
            assert [(s, r.tobytes()) for s, r in got] == [(s, r.tobytes()) for s, r in base_rows]
            planner.net.bind(fake)
            assert fast.ranked(planner, fake, seat) == base_rank
        checked += 1
    assert checked >= 20 and changed >= 10


def _sizes():
    if FULL:
        return list(range(1, 2050))
    return [0, 1, 2, 3, 15, 16, 17, 23, 24, 25, 31, 33, 64, 127, 128, 129, 255, 257, 1000, 2049, 5, 1]


def test_global_kernel_is_byte_identical_to_forward_f32(monkeypatch):
    kernel = _kernel()
    if kernel is None:
        pytest.skip('optional native _tiles_accel_v3 build absent')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    net = _random_v3(193, 'float32')
    net._build_native_engine(kernel)
    engine = net._native_engine
    rng = np.random.default_rng(193)
    pool = (.1 + .2 * rng.standard_normal((4096, e3.WIDTH))).astype(np.float32)
    for b in _sizes():     # alternate sizes: stale padding and workspace reuse after a grow
        rows = pool[rng.integers(len(pool), size=b)]
        for standardize in (True, False):
            want = np.empty(b, dtype=np.float32)
            got = np.full_like(want, np.nan)
            kernel.forward_f32(engine, rows, want, standardize)
            kernel.forward_global_f32(engine, rows, got, standardize)
            assert np.isfinite(got).all() and got.tobytes() == want.tobytes(), (b, standardize)
    with pytest.raises(ValueError, match='out must'):
        kernel.forward_global_f32(engine, pool[:3], np.empty(2, dtype=np.float32))
    with pytest.raises(ValueError, match='x must'):
        kernel.forward_global_f32(engine, pool[:3, :-1].copy(), np.empty(3, dtype=np.float32))


def test_global_forward_keeps_the_served_chunks(monkeypatch):
    kernel = _kernel()
    if kernel is None:
        pytest.skip('optional native _tiles_accel_v3 build absent')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    stock, quick = _random_v3(3, 'float32'), _random_v3(3, 'float32')
    stock._build_native_engine(kernel)
    quick._build_native_engine(kernel)
    fast.global_forward(quick)
    rows = (.1 + .2 * np.random.default_rng(3).standard_normal((300, e3.WIDTH)))
    assert quick.logits(rows).tobytes() == stock.logits(rows).tobytes()
    with pytest.raises(ValueError, match='float32 native v3 kernel'):
        fast.global_forward(_random_v3(3, 'float64'))


def test_class_composition_keeps_the_stock_stack():
    pytest.importorskip('torch')
    from catan_ai.devcard_planner import DevCardMixin
    from scripts.joint_rank import ServingPlanner
    from scripts.value_placement import ValuePlacementMixin
    from scripts.vpto_perf_picker import LazyPicker

    class Stack(vh.ValueHeuristicMixin, ValuePlacementMixin, DevCardMixin, ServingPlanner):
        VH = 'to'

    cls = fast.fast_class(Stack)
    assert cls._pick is DevCardMixin._pick
    assert cls.choose is vh.ValueHeuristicMixin.choose
    assert cls.ranked_offers is fast.OfferMixinV3.ranked_offers
    assert cls.mro().index(DevCardMixin) < cls.mro().index(LazyPicker) < cls.mro().index(ServingPlanner)
    with pytest.raises(TypeError):
        fast.fast_class(object)


def test_fast_seat_refuses_a_v2_stem():
    with pytest.raises(ValueError, match='encoder-v3 export only'):
        fast.make_fast_planner('checkpoints/value-t15c', random.Random(0))


# ------------------------------------------------------------------------------------------- arena admission
T16V3 = 'checkpoints/value-t16v3'


def _admission():
    from scripts import openhex_arena as cli
    from tools.openhex.arena import AdmissionRefused
    return cli, AdmissionRefused


FAST_SPEC = f'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:{T16V3}'
FAST_CONFIG = {'role': 'dev', 'tiles_dtype': 'float32', 'tiles_accel': True,
               'tiles_qualification': {'seed': 16151024, 'games': 2},
               'matchups': [{'name': 'a', 'candidate': FAST_SPEC, 'opponents': [FAST_SPEC] * 3}]}


class _Net:
    dtype_name = 'float32'
    _native_engine = object()


class _Bot:
    net = setup_net = _Net()


@pytest.fixture
def admission(monkeypatch):
    from scripts import value_swap_seat as vss
    cli, refused = _admission()
    monkeypatch.setattr(cli, '_accel_binary', lambda: {'tiles_binary': 'x.so', 'tiles_binary_sha256': 'f' * 64})
    monkeypatch.setattr(vss, 'native_kernel_v3', lambda: {'tiles_v3_binary': 'v3.so', 'tiles_v3_binary_sha256': 'e' * 64})
    built = []
    monkeypatch.setattr(fast, 'make_fast_planner', lambda stem, rng, dtype=None: built.append((stem, dtype)) or _Bot())
    return cli, refused, built


def test_admission_parses_the_fast_seat_and_refuses_unknown_ones():
    cli, refused = _admission()
    from scripts.value_swap_seat import FACTORY_BASES
    assert cli._swap_seat(FAST_SPEC) == (T16V3, FACTORY_BASES['make_r16_vp_to_v3_seat'])
    assert cli._swap_seats(FAST_CONFIG) == [FAST_SPEC] and cli._ours_policies(FAST_CONFIG) == []
    for bad in ('plugin:scripts.vpto_perf_v3:make:checkpoints/value-t16v3',
                'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:checkpoints/value-t15c'):
        with pytest.raises(refused, match='unknown fast v3 seat'):
            cli._swap_seat(bad)


def test_admission_qualifies_the_fast_path_itself_and_seals_identity_and_v3_binary(admission, monkeypatch):
    from catan_ai import arena_tiles as at
    cli, _, built = admission
    calls = []
    monkeypatch.setattr(fast, 'traces', lambda stem, seed, games, dtype: calls.append((stem, dtype)) or
                        [f'{stem}-{s}' for s in range(seed, seed + games)])
    monkeypatch.setattr('scripts.value_swap_seat.traces', lambda *a, **k: pytest.fail('stock traces substituted'))
    env = {'CATAN_TILES_ACCEL': '1'}
    record = cli.bind_tiles(FAST_CONFIG, environ=env)
    assert env[at.ENV] == 'float32'
    assert calls == [(T16V3, 'float64'), (T16V3, 'float32')]
    assert record['qualification'][FAST_SPEC]['pass'] and record['qualification'][FAST_SPEC]['games'] == 2
    assert record['identities'] == {FAST_SPEC: at.ACCEL_IDENTITY}
    assert record['tiles_v3_binary'] == 'v3.so' and record['tiles_v3_binary_sha256'] == 'e' * 64
    assert built == [(T16V3, None)]          # attested on the fast build at the bound dtype


def test_admission_refuses_the_fast_seat_on_a_trace_mismatch(admission, monkeypatch):
    from catan_ai import arena_tiles as at
    cli, refused, built = admission

    def trace(stem, seed, games, dtype):
        out = [f'{stem}-{s}' for s in range(seed, seed + games)]
        if dtype == 'float32':
            out[1] += 'x'
        return out
    monkeypatch.setattr(fast, 'traces', trace)
    env = {'CATAN_TILES_ACCEL': '1'}
    with pytest.raises(refused, match='16151025'):
        cli.bind_tiles(FAST_CONFIG, environ=env)
    assert at.ENV not in env and not built


def test_admission_refuses_the_fast_seat_without_the_v3_kernel(admission, monkeypatch):
    cli, refused, built = admission
    monkeypatch.setattr('scripts.value_swap_seat.native_kernel_v3', lambda: None)
    monkeypatch.setattr(fast, 'traces', lambda *a: pytest.fail('qualified without a v3 kernel'))
    with pytest.raises(refused, match='v3 Accelerate kernel'):
        cli.bind_tiles(FAST_CONFIG, environ={'CATAN_TILES_ACCEL': '1'})
    assert not built


def test_admission_refuses_a_fast_seat_that_does_not_attest(admission, monkeypatch):
    cli, refused, _ = admission
    monkeypatch.setattr(fast, 'traces', lambda stem, seed, games, dtype: ['t'] * games)

    def unattested(stem, rng, dtype=None):
        raise ValueError('declared float32 Accelerate, but the loaded nets run numpy')
    monkeypatch.setattr(fast, 'make_fast_planner', unattested)
    with pytest.raises(refused, match=r'make_r16_vp_to_v3_fast_seat.*float32 Accelerate'):
        cli.bind_tiles(FAST_CONFIG, environ={'CATAN_TILES_ACCEL': '1'})


def test_fast_planner_binds_the_global_kernel_only_at_float32(monkeypatch):
    """Explicit dtypes (qualification traces): float64 keeps NumPy, float32 binds forward_global_f32; a seat build
    (dtype None) needs the bound float32 arena dtype."""
    pytest.importorskip('torch')
    from catan_ai import arena_tiles as at
    from scripts import value_swap_seat as vss
    from scripts.joint_rank import ServingPlanner

    class Stub(ServingPlanner):
        VH, read_history = 'to', None

        def __init__(self):
            self.net = type('Serving', (), {'seat_rows': None, 'inner': object()})()
    bound = []
    monkeypatch.setattr(vss, 'make_planner', lambda stem, rng, dtype=None, base=None: Stub())
    monkeypatch.setattr(fast, 'global_forward', lambda inner: bound.append(inner))
    monkeypatch.delenv(at.ENV, raising=False)
    fast.make_fast_planner(T16V3, random.Random(0), 'float64')
    assert bound == []
    fast.make_fast_planner(T16V3, random.Random(0), 'float32')
    assert len(bound) == 1
    with pytest.raises(ValueError, match='declared float32 arena dtype'):
        fast.make_fast_planner(T16V3, random.Random(0))
