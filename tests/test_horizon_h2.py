"""The two-turn horizon seat (``value_swap_seat.make_r19_h2_seat``; scripts/horizon_h2.py; experiments/r19-h2-gs-dev.json).

* routing: the factory is Release 19's stacked base with ``H2Mixin`` in front, on a ``PINS_V3`` stem only, and the
  arena recognises it as a value-swap seat (qualified and attested like every other; no generic plugin bypass);
* the round model: production by the board (settlement 1, city 2, robber blocked, bank shortage), 7s discard,
  deterministic public dice streams, trade completions and next-turn build options;
* with the horizon off the seat plays Release 19 move for move; with it on it is deterministic and differs;
* the plan choice and the offers read no hidden information (redealt deck, hands and development cards)."""
import copy
import functools
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import horizon_h2 as hz  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

T15C, T16V3 = 'checkpoints/value-t15c', 'checkpoints/value-t16v3'
R19_BASE = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
H2_BASE = seat.FACTORY_BASES['make_r19_h2_seat']
H2_SEAT = f'{cli.SWAP_MODULE}make_r19_h2_seat:{T16V3}'
R19_SEAT = f'{cli.SWAP_MODULE}make_r16_vp_to_v3_seat:{T16V3}'
H2_FAST = f'{cli.FAST_V3_MODULE}make_r19_h2_fast_seat:{T16V3}'
R19_FAST = f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:{T16V3}'
SEED = 173
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_h2_seat_is_release_19_with_the_mixin(monkeypatch):
    assert seat.H2_BASES == {H2_BASE: R19_BASE} and H2_BASE in seat.BASES
    calls = []
    monkeypatch.setattr(seat, 'make_r15_seat', lambda **kw: calls.append(kw) or 'seat')
    assert seat.make_r19_h2_seat(client=1, color='red', seed=9, arg=T16V3) == 'seat'
    assert calls == [dict(client=1, color='red', seed=9, arg=T16V3, counting=True, base=H2_BASE)]
    with pytest.raises(ValueError, match='encoder-v3 export only'):
        seat.make_r19_h2_seat(client=1, color='red', seed=9, arg=T15C)
    assert cli._swap_seat(H2_SEAT) == (T16V3, H2_BASE)
    config = {'matchups': [{'candidate': H2_SEAT, 'opponents': [R19_SEAT] * 3}]}
    assert cli._swap_seats(config) == sorted([H2_SEAT, R19_SEAT])
    with pytest.raises(cli.AdmissionRefused):
        cli._swap_seat(f'{cli.SWAP_MODULE}make_r19_h3_seat:{T16V3}')


def test_fast_h2_seat_is_admitted_as_a_fast_v3_seat(monkeypatch):
    from scripts import vpto_perf_v3 as fast
    assert fast.FAST_FACTORIES == {'make_r16_vp_to_v3_fast_seat': False, 'make_r19_h2_fast_seat': True}
    assert cli._swap_seat(H2_FAST) == (T16V3, H2_BASE) and cli._swap_seat(R19_FAST) == (T16V3, R19_BASE)
    assert cli._fast_v3_horizon(H2_FAST) and not cli._fast_v3_horizon(R19_FAST)
    config = {'matchups': [{'candidate': H2_FAST, 'opponents': [R19_FAST] * 3}]}
    assert cli._swap_seats(config) == sorted([H2_FAST, R19_FAST])
    for bad in (f'{cli.FAST_V3_MODULE}make_r19_h3_fast_seat:{T16V3}', f'{cli.FAST_V3_MODULE}make_r19_h2_fast_seat:{T15C}'):
        with pytest.raises(cli.AdmissionRefused):
            cli._swap_seat(bad)
    built = []
    monkeypatch.setattr(fast, 'make_fast_planner', lambda arg, rng, dtype=None, **kw: built.append((arg, kw)) or 'bot')
    monkeypatch.setattr('tools.openhex.decide_counted.policy_seat', lambda *a, **kw: ('seat', kw['factory'](7)))
    assert fast.make_r19_h2_fast_seat(client=1, color='red', seed=9, arg=T16V3) == ('seat', 'bot')
    assert built == [(T16V3, {'horizon': True})] * 2


def _game(seed=11):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.bots import HeuristicBot
    game = Game.new([f'p{i}' for i in range(4)], seed)
    bots = [HeuristicBot(random.Random(i)) for i in range(4)]
    while game.phase in ('setup_settlement', 'setup_road'):
        p = game.current
        game.apply(p, bots[p].choose(Observation.for_policy(game, p, bots[p]), p))
    return game


def test_roll_round_pays_by_the_board_and_discards_on_seven():
    from catan_ai.engine import RESOURCES
    game = _game()
    seat0 = game.current
    v = sorted(game.players[seat0].settlements)[0]
    game.players[seat0].settlements.discard(v)
    game.players[seat0].cities.add(v)
    payouts = hz._payouts(game)
    for d in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
        w = game.clone()
        hz.roll_round(w, seat0, (d,))
        want = [{r: p.resources[r] for r in RESOURCES} for p in game.players]
        for i, tile in enumerate(game.board.tiles):
            if tile.number != d or i == game.robber_tile:
                continue
            for x in tile.vertices:
                for s, p in enumerate(game.players):
                    want[s][tile.resource] += (2 if x in p.cities else 1 if x in p.settlements else 0)
        assert [{r: p.resources[r] for r in RESOURCES} for p in w.players] == want, d
        assert w.turn == game.turn + 4
        assert sum(k for _, _, k in payouts.get(d, ())) == sum(map(sum, (x.values() for x in want))) - sum(
            sum(p.resources.values()) for p in game.players)
    w = game.clone()
    w.players[seat0].resources = dict(zip(RESOURCES, (5, 1, 1, 1, 1)))
    w.players[(seat0 + 1) % 4].resources = dict(zip(RESOURCES, (2.0, 2.0, 2.0, 2.0, 1.0)))
    hz.roll_round(w, seat0, (7,))
    assert w.players[seat0].resources == dict(zip(RESOURCES, (1, 1, 1, 1, 1)))
    assert sum(w.players[(seat0 + 1) % 4].resources.values()) == pytest.approx(5.0)


def test_dice_stream_is_public_and_deterministic():
    from types import SimpleNamespace
    view = SimpleNamespace(turn=40, phase='actions', events=(1, 2, 3))
    a = hz.sample_rounds(hz.decision_seed(view, 2))
    assert a == hz.sample_rounds(hz.decision_seed(SimpleNamespace(turn=40, phase='trade_response', events=()), 2))
    assert len(a) == hz.SAMPLES and all(len(r) == hz.ROLLS and all(2 <= d <= 12 for d in r) for r in a)
    assert a != hz.sample_rounds(hz.decision_seed(view, 1))
    assert a != hz.sample_rounds(hz.decision_seed(SimpleNamespace(turn=44, phase='actions', events=()), 2))


def _bank_case(ours, opp_grain):
    """``_game()`` in the actions phase: our hand ``ours`` (per RESOURCES), ``opp_grain`` grain spread over the
    opponents, every other hand empty (Codex HOLD #572 repro)."""
    from catan_ai.engine import RESOURCES, Resource
    game = _game()
    s = game.current
    game.phase = 'actions'
    for p in game.players:
        p.resources = dict.fromkeys(RESOURCES, 0)
    game.players[s].resources = dict(zip(RESOURCES, ours))
    opps = [o for o in range(4) if o != s]
    for i in range(opp_grain):
        game.players[opps[i % 3]].resources[Resource.GRAIN] += 1
    return game, s


def _grain_trades(game, s):
    return [a for a in game.legal_actions(s) if a['type'] == 'bank_trade' and a['receive'] == 'grain']


def test_trade_completions_respect_the_bank():
    """A city completed by bank/port trades is credited only when the engine would allow each exchange, the bank
    re-projected after each (one grain left cannot pay two receipts)."""
    from catan_ai.engine import Resource
    # brick, lumber, wool, grain, ore: 3 ore + 1 grain + 4 wool, the city needs one more grain.
    game, s = _bank_case((0, 0, 4, 1, 3), 18)   # every other grain held by opponents: the bank has none
    assert _grain_trades(game, s) == []
    assert not any(k == 'city_traded' for k, _ in hz.build_options(game, s))
    game, s = _bank_case((0, 0, 4, 1, 3), 17)   # one grain in the bank: the trade is legal and credited
    assert _grain_trades(game, s)
    cities = [w for k, w in hz.build_options(game, s) if k == 'city_traded']
    assert cities and all(w.players[s].resources[Resource.GRAIN] == 0 and w.players[s].resources[Resource.ORE] == 0
                          and s in {o for o, p in enumerate(w.players) if p.cities} for w in cities)
    # Two grain missing: 3 ore + 8 wool, no grain. No grain left: nothing; one left: the first exchange is legal but
    # the second is not (bank re-projected), so still no city; two left: both exchanges, the city is credited.
    game, s = _bank_case((0, 0, 8, 0, 3), 19)
    assert _grain_trades(game, s) == [] and not any(k == 'city_traded' for k, _ in hz.build_options(game, s))
    game, s = _bank_case((0, 0, 8, 0, 3), 18)
    assert _grain_trades(game, s)
    assert not any(k == 'city_traded' for k, _ in hz.build_options(game, s))
    game, s = _bank_case((0, 0, 8, 0, 3), 17)
    assert any(k == 'city_traded' for k, _ in hz.build_options(game, s))


def test_offer_actor_world_is_the_full_trade(monkeypatch):
    """Codex HOLD #572 @c340a95b repro, through offer generation: our 2 grain + 2 ore + 4 wool, opponents hold the other
    17 grain, seat 1 holds one ore; we offer one grain for one ore. The actor world scored for that offer must be the
    full trade (the recipient debited the ore and credited the grain): 0 bank grain, 0 legal grain trades, no
    ``city_traded``, and the same build options as that reference world after every sampled round of the decision."""
    from types import SimpleNamespace
    from catan_ai.engine import RESOURCES, Resource
    from catan_ai.openhex_tuned import OpenHexTunedPlanner
    game, s = _bank_case((0, 0, 4, 2, 2), 17)
    rec = next(o for o in range(4) if o != s)
    game.players[rec].resources[Resource.ORE] += 1
    view = SimpleNamespace(turn=game.turn, phase='actions', events=(), players=game.players)
    planner = SimpleNamespace(_world=lambda v: game.clone(), _gives=OpenHexTunedPlanner._gives, net=None,
                              _logits=lambda rows: [0.0] * len(rows))
    seen = []
    add = hz.TwoTurn.add

    def spy(self, world):
        if self.seat == s:
            seen.append(world)
        return add(self, world)
    monkeypatch.setattr(hz.TwoTurn, 'add', spy)
    hz.to_ranked_h2(planner, view, s)
    want = dict(zip(RESOURCES, (0, 0, 4, 1, 3)))
    actor = [w for w in seen if w.players[s].resources == want]
    assert actor, 'the grain-for-ore offer was not scored'
    ref = game.clone()
    ref.players[s].resources = dict(want)
    ref.players[rec].resources[Resource.ORE] -= 1
    ref.players[rec].resources[Resource.GRAIN] += 1
    for w in actor:
        assert [p.resources for p in w.players] == [p.resources for p in ref.players]
        assert w.bank[Resource.GRAIN] == 0 and _grain_trades(w, s) == []
        assert not any(k == 'city_traded' for k, _ in hz.build_options(w, s))
        for rolls in hz.sample_rounds(hz.decision_seed(view, s)):
            a, b = w.clone(), ref.clone()
            hz.roll_round(a, s, rolls)
            hz.roll_round(b, s, rolls)
            assert [k for k, _ in hz.build_options(a, s)] == [k for k, _ in hz.build_options(b, s)], rolls


def test_completions_and_build_options():
    from catan_ai.engine import COSTS, RESOURCES, Resource
    game, s = _bank_case((1, 1, 5, 0, 0), 0)   # brick, lumber, wool x5, no grain: one exchange completes a settlement
    worlds = hz._completions(game, s, COSTS['settlement'])
    assert [w.players[s].resources[Resource.GRAIN] for w in worlds] == [1] * len(worlds) and worlds
    assert all(w.players[s].resources[Resource.WOOL] >= 1 for w in worlds)
    game, s = _bank_case((0, 0, 0, 0, 0), 0)
    assert hz._completions(game, s, COSTS['settlement']) == []
    game = _game()
    s = game.current
    game.phase = 'actions'
    game.players[s].resources = dict(zip(RESOURCES, (2, 2, 1, 1, 0)))
    kinds = {k for k, _ in hz.build_options(game, s)}
    assert {'none', 'road'} <= kinds
    for kind, w in hz.build_options(game, s):
        spent = {r: game.players[s].resources[r] - w.players[s].resources[r] for r in RESOURCES}
        if kind == 'road':
            assert spent == {**dict.fromkeys(RESOURCES, 0), Resource.BRICK: 1, Resource.LUMBER: 1}
        if kind == 'road_settlement':
            assert spent == dict(zip(RESOURCES, (2, 2, 1, 1, 0)))


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t16v3'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def _play(make, s=SEED, max_turn=1000):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], s)
    bots = [make(random.Random(s * 17 + i + 1)) for i in range(4)]
    trace, states = [], []
    while game.winner is None and game.turn < max_turn:
        p = game.current
        states.append((copy.deepcopy(game), p))
        action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
        trace.append((p, action))
        game.apply(p, action)
    return trace, (game.winner, game.turn), bots, states


MAX_TURN = 60   # long enough for every decision class (expansion picks, offers) and both arms to diverge


@functools.lru_cache(maxsize=1)
def _h2_game():
    return _play(lambda rng: seat.make_planner(T16V3, rng, 'float64', H2_BASE), max_turn=MAX_TURN)


def test_horizon_off_is_release_19_move_for_move(monkeypatch):
    _local_weights()
    want, want_end, _, _ = _play(lambda rng: seat.make_planner(T16V3, rng, 'float64', R19_BASE), max_turn=MAX_TURN)
    monkeypatch.setattr(hz, 'ENABLED', False)
    got, end, bots, _ = _play(lambda rng: seat.make_planner(T16V3, rng, 'float64', H2_BASE), max_turn=MAX_TURN)
    assert all(isinstance(b, hz.H2Mixin) and not b.H2 for b in bots)
    assert all(b.admission_identity()['horizon'] == 'off' for b in bots)
    assert got == want and end == want_end


def _fast(horizon):
    from scripts.vpto_perf_v3 import make_fast_planner
    return lambda rng: make_fast_planner(T16V3, rng, 'float64', horizon=horizon)


def test_fast_seat_with_horizon_off_is_release_19_move_for_move(monkeypatch):
    """The screen's arms run on the #517 fast path: with the horizon off the fast H2 build plays stock Release 19."""
    _local_weights()
    want, want_end, _, _ = _play(lambda rng: seat.make_planner(T16V3, rng, 'float64', R19_BASE), max_turn=MAX_TURN)
    monkeypatch.setattr(hz, 'ENABLED', False)
    got, end, bots, _ = _play(_fast(True), max_turn=MAX_TURN)
    assert all(isinstance(b, hz.H2Mixin) and not b.H2 for b in bots)
    assert got == want and end == want_end


def test_fast_seat_with_horizon_on_is_the_stock_h2_seat():
    """The lazy picker changes no decision under H2 either: the fast H2 build plays the stock H2 game."""
    _local_weights()
    trace, end, _, _ = _h2_game()
    got, got_end, bots, _ = _play(_fast(True), max_turn=MAX_TURN)
    assert all(b.H2 for b in bots)
    assert (got, got_end) == (trace, end)


def test_horizon_on_is_deterministic_and_changes_play():
    _local_weights()
    trace, end, bots, _ = _h2_game()
    again, again_end, _, _ = _play(lambda rng: seat.make_planner(T16V3, rng, 'float64', H2_BASE), max_turn=MAX_TURN)
    assert (again, again_end) == (trace, end)
    r19, _, _, _ = _play(lambda rng: seat.make_planner(T16V3, rng, 'float64', R19_BASE), max_turn=MAX_TURN)
    assert trace != r19
    stats = [b.h2_stats for b in bots]
    assert sum(s['h2_picks'] for s in stats) > 0 and sum(s['offer_calls'] for s in stats) > 0
    assert all(b.admission_identity()['horizon'] == hz.RULE for b in bots)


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


def test_h2_reads_no_hidden_information():
    """At actions-phase states of an H2 game: the H2-rescored plan values, the pick and the two-turn offers are
    identical after the deck, every opponent hand and every opponent development card are redealt."""
    _local_weights()
    from catan_ai.observation import Observation
    _, _, _, states = _h2_game()
    a = seat.make_planner(T16V3, random.Random(SEED * 17 + 1), 'float64', H2_BASE)
    rng = random.Random(5)

    def view(game, s):
        v = Observation.for_policy(game, s, a)
        a.net.bind(v)
        return v

    def probe(v, s):
        a._pick_memo = a._h2_memo = None
        before = a.h2_stats['h2_picks']
        pick = a._pick(v, s)
        return pick, a.h2_stats['h2_picks'] > before, hz.to_ranked_h2(a, v, s)
    checked = hands = cards = rescored = offers = 0
    for game, s in [(g, p) for g, p in states if g.phase == 'actions'][::5][:30]:
        first = probe(view(game, s), s)
        hidden = _redeal(game, s, rng)
        hands += any(hidden.players[o].resources != game.players[o].resources for o in range(4) if o != s)
        cards += any(hidden.players[o].development != game.players[o].development for o in range(4) if o != s)
        assert probe(view(hidden, s), s) == first
        checked += 1
        rescored += first[1]
        offers += bool(first[2])
    assert checked >= 20 and hands > 0 and cards > 0 and rescored > 0 and offers > 0


# ------------------------------------------------------------------------------------------- arena
@needs_openhex
def test_h2_seat_is_healthy_in_the_arena():
    _local_weights()
    from tools.openhex import arena
    row = arena.play_game(306, 2, [H2_SEAT, R19_SEAT, R19_SEAT, 'native:random'], max_actions=1500)[0]
    assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    assert row['reply_fallbacks'][row['candidate_position']] == 0
