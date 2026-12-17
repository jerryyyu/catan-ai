"""R16-VP + TO on the encoder-v3 value net t16v3 (seat ``value_swap_seat.make_r16_vp_to_v3_seat``;
experiments/v3-on-vpto-dev.json).

* routing: the factory is ``make_r16_vp_to_seat``'s stacked base on a ``PINS_V3`` stem and refuses a v2 stem;
* every value call goes through v3 (spy over a native game): plan scoring, trade answers, TO offers and the vplace
  end-of-setup scores all reach the t16v3 net on 1,797-wide rows; only the P1 placement net reads v2 rows;
* the TO offer batches score each seat's rows under ``seat_rows(seat)`` (a v2 net keeps the one-batch path);
* swapped back (a v3 net that is t15c zero-extended) the seat plays the VP+TO game move for move;
* deterministic; the placement, offer and v3 belief features read no hidden information (redealt deck, hands and
  development cards); in the arena it is healthy (0 rejected actions) and counts strictly with 0 fallbacks."""
from contextlib import contextmanager
import copy
import functools
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import trade_answers_r15 as ta  # noqa: E402
from scripts import value_heuristics_r16 as vh  # noqa: E402
from scripts import value_placement as vp  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
T16V3 = 'checkpoints/value-t16v3'
VPTO = f'{cli.SWAP_MODULE}make_r16_vp_to_seat:{T15C}'
VPTO_V3 = f'{cli.SWAP_MODULE}make_r16_vp_to_v3_seat:{T16V3}'
STACK = seat.FACTORY_BASES['make_r16_vp_to_seat']
SEED = 173
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_v3_seat_is_the_vp_to_seat_on_a_v3_stem(monkeypatch):
    assert seat.FACTORY_BASES['make_r16_vp_to_v3_seat'] == STACK
    assert T16V3 in seat.PINS_V3 and T16V3 not in seat.PINS and seat.PINS_V3[T16V3][0] == 't16v3'
    calls = []
    monkeypatch.setattr(seat, 'make_r15_seat', lambda **kw: calls.append(kw) or 'seat')
    assert seat.make_r16_vp_to_v3_seat(client=1, color='red', seed=9, arg=T16V3) == 'seat'
    assert calls == [dict(client=1, color='red', seed=9, arg=T16V3, counting=True, base=STACK)]
    with pytest.raises(ValueError, match='encoder-v3 export only'):
        seat.make_r16_vp_to_v3_seat(client=1, color='red', seed=9, arg=T15C)
    assert cli._swap_seat(VPTO_V3) == (T16V3, STACK)
    config = {'matchups': [{'candidate': VPTO_V3, 'opponents': [VPTO, VPTO, VPTO]}]}
    assert cli._swap_seats(config) == sorted([VPTO, VPTO_V3]) and cli._ours_policies(config) == []


def test_to_probs_score_each_seats_rows_under_its_own_perspective(monkeypatch):
    """v2 net: one batch (VP+TO unchanged). v3 net (``seat_rows``): one batch per seat, inside ``seat_rows(seat)``,
    results back in the pairs' order."""
    monkeypatch.setattr('catan_ai.encoding.encode_world', lambda w, s: (w, s))
    calls = []

    class V3Like:
        current = None

        @contextmanager
        def seat_rows(self, s):
            self.current = s
            yield self
            self.current = None

    pairs = [('g', 0), ('g', 2), ('c1', 0), ('c1', 2), ('c2', 0), ('c2', 3)]
    for net, want in ((SimpleNamespace(), [(6, None)]), (V3Like(), [(3, 0), (2, 2), (1, 3)])):
        calls.clear()
        planner = SimpleNamespace(net=net)
        planner._logits = lambda rows, p=planner: (calls.append((len(rows), getattr(p.net, 'current', None)))
                                                   or [float(hash(r) % 7) for r in rows])
        got = vh.probs(planner, pairs)
        assert calls == want
        assert got == [vh._sigmoid(float(hash(r) % 7)) for r in pairs]


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c', 'value-t16v3'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def _zero_extended(net):
    """t15c as an encoder-v3 net: every new input column carries zero weight, so it computes t15c on v3 rows."""
    import numpy as np
    w = dict(net.w)
    for name, extra in (('tile', 42), ('player', 9), ('glob', 41)):
        w[f'{name}.weight'] = np.concatenate([w[f'{name}.weight'], np.zeros((w[f'{name}.weight'].shape[0], extra))], 1)
    return seat._v3().TilesValueNetV3.from_arrays(w, np.concatenate([net.mean, np.zeros(473)]),
                                                 np.concatenate([net.sd, np.ones(473)]), embed=net.embed,
                                                 dtype='float64')


def _swapped_back(rng):
    bot = seat.make_planner(T15C, rng, 'float64', STACK)
    return seat._v3().bind_planner(bot, _zero_extended(bot.net))


def _play(make, s=SEED, built=None):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], s)
    bots = [make(random.Random(s * 17 + i + 1)) for i in range(4)]
    if built is not None:
        built(bots)
    trace, states = [], []
    while game.winner is None and game.turn < 1000:
        p = game.current
        states.append((copy.deepcopy(game), p))
        action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
        trace.append((p, action))
        game.apply(p, action)
    return trace, (game.winner, game.turn), bots, states


def _v3(rng):
    return seat.make_planner(T16V3, rng, 'float64', STACK)


@functools.lru_cache(maxsize=1)
def _games():
    return {'v3': _play(_v3)}


def test_every_value_call_goes_through_v3(monkeypatch):
    """Spy on every tiles-net forward pass of a native v3 game: plan scoring, trade answers, TO offers and vplace
    scores reach the t16v3 net (1,797-wide rows); the only other net is the P1 placement net (1,324)."""
    _local_weights()
    from catan_ai.tiles_value import TilesValueNet
    TilesValueNetV3, V3ServingNet = seat._v3().TilesValueNetV3, seat._v3().V3ServingNet
    site, calls = ['build'], []   # construction (the base release's own T12s net, replaced by the swap) is not play
    forward = TilesValueNet.logits

    def spy(self, rows):
        calls.append((self, len(rows[0]) if len(rows) else 0, site[-1]))
        return forward(self, rows)
    monkeypatch.setattr(TilesValueNet, 'logits', spy)

    def flagged(name, fn):
        def run(*a, **k):
            site.append(name)
            try:
                return fn(*a, **k)
            finally:
                site.pop()
        return run
    monkeypatch.setattr(vp._Rollouts, 'score', flagged('vplace', vp._Rollouts.score))
    monkeypatch.setattr(vh, 'probs', flagged('to', vh.probs))
    monkeypatch.setattr(ta, 'value_answer', flagged('ta', ta.value_answer))
    _, _, bots, _ = _play(_v3, built=lambda bots: site.__setitem__(0, 'plan'))
    setup_nets = {id(b.setup_net) for b in bots}
    inner = {id(b.net.inner) for b in bots}
    assert all(isinstance(b.net, V3ServingNet) and b.net.meta['npz_sha256'] == seat.PINS_V3[T16V3][1] for b in bots)
    v3_sites = set()
    for net, width, where in calls:
        if where == 'build':
            continue
        if id(net) in setup_nets:
            assert width == 1324 and type(net) is TilesValueNet
        else:
            assert id(net) in inner and isinstance(net, TilesValueNetV3) and width == 1797, (where, width, type(net).__name__, net.meta.get('value_arm'), net.meta.get('npz_sha256'))
            v3_sites.add(where)
    assert v3_sites == {'plan', 'vplace', 'to', 'ta'}
    assert sum(b.vh_stats['offer_calls'] for b in bots) > 0


def test_swapped_back_it_plays_the_vp_to_game():
    """A v3 net that is t15c zero-extended, bound exactly as t16v3 is, plays the VP+TO (t15c) game move for move:
    the v3 seat changes only the net, not the policy around it."""
    _local_weights()
    want, want_end, _, _ = _play(lambda rng: seat.make_planner(T15C, rng, 'float64', STACK))
    got, end, bots, _ = _play(_swapped_back)
    assert all(isinstance(b.net, seat._v3().V3ServingNet) for b in bots)
    assert got == want and end == want_end


def test_v3_seat_is_deterministic_and_differs_from_t15c():
    _local_weights()
    first = seat.traces(T16V3, SEED, 1, 'float64', base=STACK)
    assert seat.traces(T16V3, SEED, 1, 'float64', base=STACK) == first
    assert first != seat.traces(T15C, SEED, 1, 'float64', base=STACK)


def _redeal(game, s, rng):
    """Hidden information redealt: deck order, every opponent's hand and development cards (same counts)."""
    from catan_ai.engine import Resource
    g = copy.deepcopy(game)
    rng.shuffle(g.deck)
    for o, p in enumerate(g.players):
        if o == s:
            continue
        total = sum(p.resources.values())
        hand = dict.fromkeys(Resource, 0)
        for _ in range(total):
            hand[rng.choice(list(Resource))] += 1
        p.resources = hand
        p.development = [(rng.choice(['knight', 'victory_point', 'monopoly', 'road_building', 'year_of_plenty']),
                          turn) for _, turn in p.development]
    return g


def _v3_rows(bot, view, s):
    """Every seat's v3 row of our counted world, each under its own perspective's context (belief features included)."""
    import numpy as np
    from catan_ai.encoding import encode_world
    seat._v3()   # puts scripts/ (encoding_v3) on the path
    from encoding_v3 import V3Rows
    world = bot._world(view)
    return np.stack([V3Rows(view, o)([encode_world(world, o)])[0] for o in range(4)])


def test_v3_seat_reads_no_hidden_information():
    _local_weights()
    import numpy as np
    from catan_ai.observation import Observation
    _, _, _, states = _games()['v3']
    a = _v3(random.Random(SEED * 17 + 1))
    rng = random.Random(5)

    def view(game, s):
        v = Observation.for_policy(game, s, a)
        a.net.bind(v)
        return v
    for game, s in [(g, p) for g, p in states if g.phase in vp.SETUP][::3]:
        first = vp.choose_setup(a, view(game, s), s)
        hidden = _redeal(game, s, rng)
        assert hidden.deck != game.deck
        assert vp.choose_setup(a, view(hidden, s), s) == first
    hands = cards = 0
    for game, s in [(g, p) for g, p in states if g.phase == 'actions'][::4][:60]:
        v = view(game, s)
        first, rows = vh.to_ranked(a, v, s), _v3_rows(a, v, s)
        hidden = _redeal(game, s, rng)
        hands += any(hidden.players[o].resources != game.players[o].resources for o in range(4) if o != s)
        cards += any(hidden.players[o].development != game.players[o].development for o in range(4) if o != s)
        h = view(hidden, s)
        assert vh.to_ranked(a, h, s) == first
        assert np.array_equal(_v3_rows(a, h, s), rows)
    assert hands > 0 and cards > 0


# ------------------------------------------------------------------------------------------- arena
@needs_openhex
def test_v3_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    from tools.openhex import arena
    submitted = []
    submit = LocalTable.submit

    def recording(self, color, action):
        submitted.append((color, action))
        return submit(self, color, action)
    monkeypatch.setattr(LocalTable, 'submit', recording)
    row = arena.play_game(306, 2, [VPTO_V3, VPTO, VPTO, 'native:random'], max_actions=1500)[0]
    assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    counted = row['diagnostics'][row['candidate_position']]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert row['reply_fallbacks'][row['candidate_position']] == 0
    assert submitted
