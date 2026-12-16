"""Release 16 + value-net heuristics (``scripts/value_heuristics_r16.py``; seats ``value_swap_seat.make_r16_vh_*``).

* routing: the three seats resolve to (t15c, their base) for float32 qualification and attestation;
* each rule, on constructed positions with a scripted value function (no weights): offers keep only pairs with
  our_gain > 0 and recipient_gain <= our_gain, name the best qualifying recipient and rank by our gain; the robber
  maximizes E[P_us] - max opponent E[P] over tile x victim with the steal expected over the counted hand; the discard
  keeps the best-valued hand (capped by the served fitted score) and every step heads to the same target;
* the built planner is the Release 16 planner with ``ValueHeuristicMixin`` in front and nothing else changed;
* arms off, each plays action for action as Release 16 in native self-play and in full arena games;
* every arm's decisions are deterministic and read public / counted information only (redealt hidden opponent hands
  and development cards leave every arm's output, values included, unchanged);
* arms on, arena games are healthy (0 rejected actions) and the seat counts strictly with 0 fallbacks."""
import copy
import functools
import itertools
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
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
SPECS = {arm: f'{cli.SWAP_MODULE}make_r16_vh_{arm}_seat:{T15C}' for arm in vh.ARMS}
BASES = {arm: seat.FACTORY_BASES[f'make_r16_vh_{arm}_seat'] for arm in vh.ARMS}
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_vh_seats_route_to_their_bases(monkeypatch):
    stacked = {seat.FACTORY_BASES[f'make_r16_vh_{c}_seat']: c for c in vh.COMBOS}   # tests/test_r17_dc_seat.py
    assert seat.VH_BASES == {**{BASES[a]: a for a in vh.ARMS}, **stacked} and set(seat.VH_BASES) <= set(seat.BASES)
    assert seat.R16_BASE == seat.FACTORY_BASES['make_r15_ta_value_seat'] and 'tp' in vh.DROPPED
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    for arm, spec in SPECS.items():
        assert cli._swap_seat(spec) == (T15C, BASES[arm])
        assert cli._traces(spec, 5, 1, 'float64') == ['t'] and got[-1] == (T15C, BASES[arm])
        cli._attested(spec)
        assert built[-1] == (T15C, BASES[arm])
    config = {'matchups': [{'candidate': s, 'opponents': [CRL, CRL, CRL]} for s in [*SPECS.values(), R16]]}
    assert cli._swap_seats(config) == sorted([R16, *SPECS.values()]) and cli._ours_policies(config) == []


def test_constants_are_the_declared_ones():
    assert (vh.TO_MARGIN, vh.DC_CAP, vh.ARMS) == (0.0, 500, ('to', 'rb', 'dc'))
    with pytest.raises(ValueError):
        vh.vh_class(object, 'tp')


def _board_game(seed=3):
    from catan_ai.engine import Game
    game = Game.new([f's{i}' for i in range(4)], seed)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    return game


def _hand(**kw):
    from catan_ai.engine import RESOURCES
    return {r: kw.get(r.value, 0) for r in RESOURCES}


class Stub:
    """A planner whose counted world is a fixed game; the value function is scripted through ``vh.probs``."""
    from catan_ai.openhex_tuned import OpenHexTunedPlanner as _T
    from catan_ai.unified_planner import UnifiedPlanner as _U
    _gives = staticmethod(_T._gives)
    _victims = _U._victims

    def __init__(self, game):
        self.game = game

    def _world(self, view):
        return self.game.clone()


def _script(monkeypatch, value):
    monkeypatch.setattr(vh, 'probs', lambda planner, pairs: [value(w, s) for w, s in pairs])


W = [{'brick': 3, 'lumber': 1, 'wool': 0, 'grain': 2, 'ore': 1}, {'brick': 0, 'lumber': 2, 'wool': 3, 'grain': 1, 'ore': 1},
     {'brick': 1, 'lumber': 0, 'wool': 2, 'grain': 3, 'ore': 0}, {'brick': 2, 'lumber': 2, 'wool': 1, 'grain': 0, 'ore': 3}]


def _linear(w, s):
    return .3 + sum(W[s][r.value] * n for r, n in w.players[s].resources.items()) / 100


def test_to_offers_only_two_sided_gains_best_recipient_ranked(monkeypatch):
    from catan_ai.engine import RESOURCES, Resource
    game = _board_game()
    hands = [_hand(wool=2, ore=1), _hand(brick=1, grain=2), _hand(brick=2, lumber=1), _hand(grain=1, brick=1)]
    for p, h in zip(game.players, hands):
        p.resources = h
    _script(monkeypatch, _linear)
    got = vh.to_ranked(Stub(game), None, 0)
    want = []   # brute force over the served generator
    for give in Stub._gives(hands[0]):
        for get in RESOURCES:
            if get in give:
                continue
            best = None
            for rec in (1, 2, 3):
                if hands[rec][get] < 1:
                    continue
                ours = (W[0][get.value] - sum(W[0][r.value] * k for r, k in give.items())) / 100
                theirs = (sum(W[rec][r.value] * k for r, k in give.items()) - W[rec][get.value]) / 100
                if ours > 0 and theirs <= ours and (best is None or ours > best[0]):
                    best = (ours, rec)
            if best:
                want.append((best[0], {'type': 'offer_trade', 'recipient': best[1],
                                       'give': {r.value: k for r, k in give.items()}, 'receive': {get.value: 1}}))
    want.sort(key=lambda t: -t[0])
    assert [o for _, o in got] == [o for _, o in want] and got
    assert all(abs(a - b) < 1e-12 for (a, _), (b, _) in zip(got, want))
    # wool (our weight 0) for brick (3): every brick holder qualifies (seat 1 gains 3 <= our 3); the tie names seat 1
    assert {'type': 'offer_trade', 'recipient': 1, 'give': {'wool': 1}, 'receive': {'brick': 1}} in [o for _, o in got]
    # we gain only from brick (+.01), every recipient gains .02 per wool / ore it receives: the recipient test empties it
    _script(monkeypatch, lambda w, s: .3 + (.01 * w.players[0].resources[Resource.BRICK] if s == 0 else
                                            .02 * (w.players[s].resources[Resource.WOOL] + w.players[s].resources[Resource.ORE])))
    assert vh.to_ranked(Stub(game), None, 0) == []


def _touches(game, tile, s):
    p = game.players[s]
    return any(v in p.settlements or v in p.cities for v in game.board.tiles[tile].vertices)


def test_rb_maximizes_our_minus_best_opponent_expected_over_the_steal(monkeypatch):
    game = _board_game()
    hands = [_hand(brick=1), _hand(wool=1, ore=1), _hand(brick=3, lumber=3, grain=3), _hand(ore=2)]
    for p, h in zip(game.players, hands):
        p.resources = h

    def value(w, s):   # seat 2 is the leader; a blocked seat loses .1, every card is worth .01
        return .2 + (.2 if s == 2 else 0) + .01 * sum(w.players[s].resources.values()) - .1 * _touches(w, w.robber_tile, s)
    _script(monkeypatch, value)
    tiles = [t for t in range(len(game.board.tiles)) if t != game.robber_tile]
    view = SimpleNamespace(phase='robber', actions=tuple({'type': 'move_robber', 'tile': t} for t in tiles))
    planner = Stub(game)
    scores = vh.rb_options(planner, view, 0)
    for (tile, victim), score in scores.items():   # brute force
        moved = game.clone()
        moved.robber_tile = tile
        worlds = [(1.0, moved)] if victim is None else vh._steal_worlds(moved, 0, victim)
        e = [sum(wt * value(w, s) for wt, w in worlds) for s in range(4)]
        assert abs(score - (e[0] - max(e[1:]))) < 1e-12
        assert (victim is None) == (not Stub._victims(planner, moved, 0, tile))
    choice = vh.rb_choice(planner, view, 0)
    assert max(v for k, v in scores.items() if k[0] == choice['tile']) == max(scores.values())
    assert _touches(game, choice['tile'], 2) and not _touches(game, choice['tile'], 0)
    # the steal step picks the leader on that tile with the same rule
    game.robber_tile = choice['tile']
    victims = Stub._victims(planner, game, 0, choice['tile'])
    steal = SimpleNamespace(phase='steal', actions=tuple({'type': 'steal', 'victim': v} for v in victims))
    assert vh.rb_choice(planner, steal, 0) == {'type': 'steal', 'victim': 2}
    # the expectation is over the counted hand: seat 3's two ore give one world, seat 1's wool + ore two halves
    assert [w for w, _ in vh._steal_worlds(game, 0, 3)] == [1.0]
    assert sorted(w for w, _ in vh._steal_worlds(game, 0, 1)) == [.5, .5]


def test_dc_keeps_the_best_valued_hand_and_steps_toward_it(monkeypatch):
    from catan_ai.engine import RESOURCES
    game = _board_game()
    game.players[0].resources = _hand(brick=3, lumber=2, wool=4, grain=1, ore=2)
    _script(monkeypatch, _linear)
    planner = Stub(game)

    def view_of(g, k):
        return SimpleNamespace(discard_remaining={0: k}, players=[SimpleNamespace(resources=dict(g.players[0].resources))])
    hand = tuple(game.players[0].resources[r] for r in RESOURCES)
    sets = vh._discard_sets(hand, 6)
    assert len(sets) == len(set(sets)) and all(sum(s) == 6 and all(d <= h for d, h in zip(s, hand)) for s in sets)
    assert len(sets) == sum(1 for s in itertools.product(*(range(h + 1) for h in hand)) if sum(s) == 6)
    target, n = vh.dc_target(planner, view_of(game, 6), 0)
    value = [W[0][r.value] for r in RESOURCES]
    best = max((tuple(h - d for h, d in zip(hand, s)) for s in sets), key=lambda kept: sum(v * k for v, k in zip(value, kept)))
    assert target == best == (3, 2, 0, 1, 0) and n == len(sets)
    k = 6
    while k:   # each step heads to the same target, and recomputing from the smaller hand agrees
        step = vh.dc_action(view_of(game, k), 0, target)
        game.players[0].resources[next(r for r in RESOURCES if r.value == step['resource'])] -= 1
        k -= 1
        if k:
            assert vh.dc_target(planner, view_of(game, k), 0)[0] == target
    assert tuple(game.players[0].resources[r] for r in RESOURCES) == target
    # more sets than the cap: only the DC_CAP best by the served fitted score are valued
    game.players[0].resources = _hand(brick=3, lumber=2, wool=4, grain=1, ore=2)
    planner._make_plan_node = lambda g, s: None
    planner._eval_plan_node = lambda node, s, b, lumber, w, g, o, depth: -b   # the fitted score prefers no brick
    monkeypatch.setattr(vh, 'DC_CAP', 3)
    target, n = vh.dc_target(planner, view_of(game, 6), 0)
    assert n == 3 and target[0] == 0


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_vh_planners_are_r16_with_the_mixin_in_front():
    _local_weights()
    r16 = seat.make_planner(T15C, random.Random(7), base=seat.R16_BASE)
    for arm, base in BASES.items():
        bot = seat.make_planner(T15C, random.Random(7), base=base)
        assert type(bot).__name__ == f'ValueHeuristic_{arm}_' + type(r16).__name__
        assert type(bot).__mro__[1] is vh.ValueHeuristicMixin and type(bot).__mro__[5:] == type(r16).__mro__[3:]
        assert [c.__name__ for c in type(bot).__mro__[2:]] == [c.__name__ for c in type(r16).__mro__]
        assert bot.VH == arm and bot.TA == 'value' and bot.cfg == r16.cfg and bot.model is r16.model
        assert bot.net.meta['npz_sha256'] == r16.net.meta['npz_sha256'] == seat.PINS[T15C][1]
        assert bot.rng.getstate() == r16.rng.getstate() and bot.joint_sha256 == r16.joint_sha256
        ident = bot.admission_identity()
        assert ident['value_arm'] == 't15c' and ident['trade_answers'].startswith('value')
        assert ident['value_heuristics'].startswith(arm)
    assert 'value_heuristics' not in r16.admission_identity()


def test_vh_off_equals_r16_in_native_self_play(monkeypatch):
    _local_weights()
    want = seat.traces(T15C, 173, 1, 'float64', base=seat.R16_BASE)
    monkeypatch.setattr(vh, 'ENABLED', False)
    for base in BASES.values():
        assert seat.traces(T15C, 173, 1, 'float64', base=base) == want
    monkeypatch.setattr(vh, 'ENABLED', True)
    for base in BASES.values():   # seed 173 has offers, 7-roll robbers and discards each arm decides differently
        assert seat.traces(T15C, 173, 1, 'float64', base=base) != want


@functools.lru_cache(maxsize=1)
def _decisions():
    """{arm: [(game copy, seat)]} at every decision an arm owns in Release 16 native self-play on seeds 173-174."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = {arm: [] for arm in vh.ARMS}
    for s in (173, 174):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', seat.R16_BASE) for i in range(4)]
        while game.winner is None and game.turn < 1000:
            c = game.current
            view = Observation.for_policy(game, c, bots[c])
            kinds = {a['type'] for a in view.actions}
            action = bots[c].choose(view, c)
            arm = ('rb' if kinds & {'move_robber', 'steal'} else 'dc' if 'discard' in kinds
                   else 'to' if view.phase == 'actions' and action['type'] in ('end_turn', 'offer_trade') else None)
            if arm:
                out[arm].append((copy.deepcopy(game), c))
            game.apply(c, action)
    return out


def _redeal(game, s, rng):
    """Every opponent's resource hand and development cards redealt with the same counts (hidden information)."""
    from catan_ai.engine import Resource
    g = copy.deepcopy(game)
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


ARM_FN = {'to': vh.to_ranked, 'rb': vh.rb_options, 'dc': vh.dc_target}


@pytest.mark.parametrize('arm', vh.ARMS)
def test_arm_is_deterministic_and_reads_no_hidden_information(arm):
    _local_weights()
    from catan_ai.observation import Observation
    states = _decisions()[arm][:40]
    assert len(states) >= 8
    a = seat.make_planner(T15C, random.Random(1), 'float64', BASES[arm])
    b = seat.make_planner(T15C, random.Random(99), 'float64', BASES[arm])
    rng = random.Random(5)
    fn = ARM_FN[arm]
    changed = 0
    for game, s in states:
        view = Observation.for_policy(game, s, a)
        first = fn(a, view, s)
        assert fn(a, view, s) == first == fn(b, view, s)
        for _ in range(2):
            hidden = _redeal(game, s, rng)
            changed += any(hidden.players[o].resources != game.players[o].resources for o in range(4) if o != s)
            assert fn(a, Observation.for_policy(hidden, s, a), s) == first
    assert changed > 0   # the redeal really moved hidden cards


# ------------------------------------------------------------------------------------------- arena
def _play(monkeypatch, spec, field, games=((172, 0),)):
    from tools.openhex import arena
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(s, rotation, [spec, *field], max_actions=1500)[0] for s, rotation in games]
    for row in rows:
        assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


FIELD = [R16, R16, 'native:random']   # Release 16 opponents offer trades and roll sevens, so every arm is exercised


@needs_openhex
def test_vh_off_equals_the_r16_seat_in_arena(monkeypatch):
    _local_weights()
    want, want_rows, _ = _play(monkeypatch, R16, FIELD)
    monkeypatch.setattr(vh, 'ENABLED', False)
    for spec in SPECS.values():
        got, got_rows, _ = _play(monkeypatch, spec, FIELD)
        assert got_rows == want_rows and got == want


@needs_openhex
@pytest.mark.parametrize('arm', vh.ARMS)
def test_vh_seat_is_healthy_and_counts_strictly(monkeypatch, arm):
    _local_weights()
    _, _, rows = _play(monkeypatch, SPECS[arm], FIELD, games=((306, 2),))
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0


def test_ta_module_untouched_by_vh():
    assert ta.ARMS == ('rule', 'value') and ta.VALUE_MARGIN == 0.0
