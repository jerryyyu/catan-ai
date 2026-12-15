"""Release 15 + leader-aware trade answers (``scripts/trade_answers_r15.py``; seats ``value_swap_seat.make_r15_ta_*``).

* routing: both seats resolve to (t15c, their base) for float32 qualification and attestation, like make_r15_seat;
* the built planner is the Release 15 planner with ``TradeAnswerMixin`` in front and nothing else changed;
* arms off, each plays action for action as Release 15 in native self-play and in full arena games;
* the rule arm declines exactly the declared leaders' offers and leaves every other answer to Release 15;
* the value arm's decisions are deterministic and depend on public / counted information only (redealt hidden
  opponent hands and development cards leave every arm's answer and every value unchanged);
* arms on, arena games are healthy (0 rejected actions) and the seat counts strictly with 0 fallbacks."""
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
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

T15C = 'checkpoints/value-t15c'
R15 = f'{cli.SWAP_MODULE}make_r15_seat:{T15C}'
RULE = f'{cli.SWAP_MODULE}make_r15_ta_rule_seat:{T15C}'
VALUE = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
RULE_BASE, VALUE_BASE = seat.FACTORY_BASES['make_r15_ta_rule_seat'], seat.FACTORY_BASES['make_r15_ta_value_seat']
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
FIELD = ['native:random', 'native:random', 'native:random']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_ta_seats_route_to_their_bases(monkeypatch):
    assert seat.TA_BASES == {RULE_BASE: 'rule', VALUE_BASE: 'value'} and set(seat.TA_BASES) <= set(seat.BASES)
    got, built = [], []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, base)) or ['t'])
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)))
    for spec, base in ((RULE, RULE_BASE), (VALUE, VALUE_BASE)):
        assert cli._swap_seat(spec) == (T15C, base)
        assert cli._traces(spec, 5, 1, 'float64') == ['t'] and got[-1] == (T15C, base)
        cli._attested(spec)
        assert built[-1] == (T15C, base)
    config = {'matchups': [{'candidate': RULE, 'opponents': [R15, CRL, CRL]},
                           {'candidate': VALUE, 'opponents': [CRL, CRL, CRL]}]}
    assert cli._swap_seats(config) == sorted([R15, RULE, VALUE]) and cli._ours_policies(config) == []


def _offer_view(owner_points, owner_dev, owner=1):
    players = [SimpleNamespace(public_points=3, development_count=0) for _ in range(4)]
    players[owner] = SimpleNamespace(public_points=owner_points, development_count=owner_dev)
    actions = ({'type': 'accept_trade'}, {'type': 'reject_trade'})
    return SimpleNamespace(phase='trade_response', trade_offer={'owner': owner, 'give': {'ore': 1},
                                                                'receive': {'wool': 1}}, players=players,
                           actions=actions)


@pytest.mark.parametrize('points,dev,is_leader', [(9, 0, True), (8, 0, True), (8, 3, True), (7, 1, True),
                                                  (7, 0, False), (6, 4, False), (3, 0, False)])
def test_rule_declines_exactly_the_declared_leaders(points, dev, is_leader):
    view = _offer_view(points, dev)
    accept, reject = {'type': 'accept_trade'}, {'type': 'reject_trade'}
    assert ta.leader(view, 1) is is_leader
    assert ta.arm_answer('rule', None, view, 0, accept) == (reject if is_leader else accept)
    assert ta.arm_answer('rule', None, view, 0, reject) == reject   # never turns a decline into an accept


def test_rule_constants_are_the_declared_ones():
    assert (ta.RULE_POINTS, ta.RULE_POINTS_DEV, ta.RULE_DEV, ta.VALUE_MARGIN) == (8, 7, 1, 0.0)
    assert ta.answer_options(SimpleNamespace(phase='actions', trade_offer=None, actions=())) is None
    with pytest.raises(ValueError):
        ta.answer_class(object, 'both')


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_ta_planners_are_r15_with_the_mixin_in_front():
    _local_weights()
    r15 = seat.make_planner(T15C, random.Random(7), base=seat.R14_BASE)
    for base, arm in ((RULE_BASE, 'rule'), (VALUE_BASE, 'value')):
        bot = seat.make_planner(T15C, random.Random(7), base=base)
        assert type(bot).__name__ == f'TradeAnswer_{arm}_' + type(r15).__name__
        assert type(bot).__mro__[1] is ta.TradeAnswerMixin and type(bot).__mro__[3:] == type(r15).__mro__[1:]
        assert bot.TA == arm and bot.cfg == r15.cfg and bot.model is r15.model
        assert bot.net.meta['npz_sha256'] == r15.net.meta['npz_sha256'] == seat.PINS[T15C][1]
        assert bot.rng.getstate() == r15.rng.getstate() and bot.joint_sha256 == r15.joint_sha256
        ident = bot.admission_identity()
        assert ident['value_arm'] == 't15c' and ident['trade_answers'].startswith(arm)
    assert 'trade_answers' not in r15.admission_identity()


def test_ta_off_equals_r15_in_native_self_play(monkeypatch):
    _local_weights()
    want = seat.traces(T15C, 173, 1, 'float64', base=seat.R14_BASE)
    monkeypatch.setattr(ta, 'ENABLED', False)
    for base in (RULE_BASE, VALUE_BASE):
        assert seat.traces(T15C, 173, 1, 'float64', base=base) == want
    monkeypatch.setattr(ta, 'ENABLED', True)
    for base in (RULE_BASE, VALUE_BASE):   # seed 173 has an accepted offer from an 8-point seat (turn 74)
        assert seat.traces(T15C, 173, 1, 'float64', base=base) != want


@functools.lru_cache(maxsize=1)
def _offers():
    """(game copy, responder) at every answerable offer of Release 15 native self-play on seed 173."""
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new([f'value-swap-{i}' for i in range(4)], 173)
    bots = [seat.make_planner(T15C, random.Random(173 * 17 + i + 1), 'float64', seat.R14_BASE) for i in range(4)]
    out = []
    while game.winner is None and game.turn < 1000:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        if ta.answer_options(view):
            out.append((copy.deepcopy(game), s))
        game.apply(s, bots[s].choose(view, s))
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


def test_value_arm_is_deterministic_and_reads_no_hidden_information():
    _local_weights()
    from catan_ai.observation import Observation
    offers = _offers()
    assert len(offers) >= 20
    a = seat.make_planner(T15C, random.Random(1), 'float64', VALUE_BASE)
    b = seat.make_planner(T15C, random.Random(99), 'float64', VALUE_BASE)
    rng = random.Random(5)
    changed = 0
    for game, s in offers:
        view = Observation.for_policy(game, s, a)
        first = ta.value_answer(a, view, s)
        assert ta.value_answer(a, view, s) == first == ta.value_answer(b, view, s)
        for _ in range(2):
            hidden = _redeal(game, s, rng)
            changed += any(hidden.players[o].resources != game.players[o].resources for o in range(4) if o != s)
            redealt = Observation.for_policy(hidden, s, a)
            assert ta.value_answer(a, redealt, s) == first
            assert ta.leader(redealt, view.trade_offer['owner']) == ta.leader(view, view.trade_offer['owner'])
    assert changed > 0   # the redeal really moved hidden cards


# ------------------------------------------------------------------------------------------- arena
def _play(monkeypatch, spec, field=FIELD, games=((172, 0),)):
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


@needs_openhex
def test_ta_off_equals_the_r15_seat_in_arena(monkeypatch):
    _local_weights()
    field = [R15, R15, 'native:random']   # Release 15 opponents offer trades, so answers are exercised
    want, want_rows, _ = _play(monkeypatch, R15, field)
    monkeypatch.setattr(ta, 'ENABLED', False)
    for spec in (RULE, VALUE):
        got, got_rows, _ = _play(monkeypatch, spec, field)
        assert got_rows == want_rows and got == want


@needs_openhex
@pytest.mark.parametrize('spec', [RULE, VALUE])
def test_ta_seat_is_healthy_and_counts_strictly(monkeypatch, spec):
    _local_weights()
    _, _, rows = _play(monkeypatch, spec, [R15, R15, 'native:random'], games=((306, 2),))
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
