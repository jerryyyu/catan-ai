"""R17 + DC (experiments/r17-dc.json): ``value_swap_seat.make_r16_vh_to_dc_seat``, arms 'to' and 'dc' stacked.

* routing: the seat resolves to (t15c, the ``_vh_to_dc`` base) and the base turns on exactly the 'to' and 'dc' arms;
* the mixin, on a stub base (no weights): offers go through the 'to' rule, discards through the 'dc' rule, every other
  decision returns the base action unchanged, and the admission identity names both rules;
* with local weights, in lockstep native self-play: the R17 + DC seat equals the R17 seat (``make_r16_vh_to_seat``'s
  base) move for move at every decision that is not a discard, and every discard follows the 'dc' rule (first
  resource above the target that ``dc_target`` picks at the turn's first discard step); arms off it is Release 16;
* in arena games it is healthy (0 rejected actions) and counts strictly with 0 fallbacks."""
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_heuristics_r16 as vh  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.client import REFERENCE  # noqa: E402

T15C = 'checkpoints/value-t15c'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
TO = f'{cli.SWAP_MODULE}make_r16_vh_to_seat:{T15C}'
TO_DC = f'{cli.SWAP_MODULE}make_r16_vh_to_dc_seat:{T15C}'
TO_BASE, TO_DC_BASE = seat.FACTORY_BASES['make_r16_vh_to_seat'], seat.FACTORY_BASES['make_r16_vh_to_dc_seat']
needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


# ------------------------------------------------------------------------------------------- no weights needed
def test_to_dc_seat_routes_to_the_stacked_base():
    assert TO_DC_BASE == f'{seat.R16_BASE}_vh_to_dc' and seat.VH_BASES[TO_DC_BASE] == 'to_dc'
    assert TO_DC_BASE in seat.BASES and vh.COMBOS == {'to_dc': ('to', 'dc')}
    assert vh.arms_of('to_dc') == ('to', 'dc') and vh.arms_of('to') == ('to',) and vh.arms_of(None) == ()
    assert cli._swap_seat(TO_DC) == (T15C, TO_DC_BASE) and cli._swap_seat(TO) == (T15C, TO_BASE)
    assert vh.ARMS == ('to', 'rb', 'dc') and (vh.TO_MARGIN, vh.DC_CAP) == (0.0, 500)   # component rules unchanged


class _Base:
    """Stands in for the Release 16 planner: fixed served action and offers, records calls."""

    def __init__(self):
        self.calls = []

    def admission_identity(self):
        return {'value_arm': 't15c'}

    def ranked_offers(self, view, seat):
        return ['served-offers']

    def choose(self, view, seat):
        self.calls.append(view.turn)
        return dict(view.actions[0])


def _view(kinds, turn=1, remaining=0, hand=None):
    from catan_ai.engine import RESOURCES
    acts = tuple({'type': k, 'resource': r.value} if k == 'discard' else {'type': k}
                 for k in kinds for r in (RESOURCES if k == 'discard' else (None,)))
    players = [SimpleNamespace(resources=dict(hand or {}))]
    return SimpleNamespace(actions=acts, turn=turn, discard_remaining={0: remaining}, players=players)


def test_mixin_stacks_to_and_dc_and_leaves_every_other_decision(monkeypatch):
    from catan_ai.engine import RESOURCES
    monkeypatch.setattr(vh, 'to_ranked', lambda planner, view, s: ['to-offers'])
    target = (2, 0, 0, 0, 0)   # keep both brick: the steps discard grain, the stub serves brick
    monkeypatch.setattr(vh, 'dc_target', lambda planner, view, s: (target, 1))
    bots = {arm: vh.vh_class(_Base, arm)() for arm in ('to', 'to_dc', 'dc')}
    assert bots['to_dc'].ranked_offers(None, 0) == bots['to'].ranked_offers(None, 0) == ['to-offers']
    assert bots['dc'].ranked_offers(None, 0) == ['served-offers']
    for kinds in (('end_turn', 'build_road'), ('move_robber',), ('steal',), ('roll',)):
        view = _view(kinds)
        assert bots['to_dc'].choose(view, 0) == bots['to'].choose(view, 0) == dict(view.actions[0])
    hand = {r: 0 for r in RESOURCES}
    hand[RESOURCES[0]], hand[RESOURCES[3]] = 2, 2
    view = _view(('discard',), turn=9, remaining=2, hand=hand)
    assert bots['to'].choose(view, 0) == dict(view.actions[0])   # the served discard
    want = vh.dc_action(view, 0, target)
    assert want == {'type': 'discard', 'resource': RESOURCES[3].value} != dict(view.actions[0])
    assert bots['to_dc'].choose(view, 0) == bots['dc'].choose(view, 0) == want
    assert bots['to_dc'].vh_stats['flips'] == 1 and bots['to_dc'].calls[-1] == 9   # the base still ran first
    ident = bots['to_dc'].admission_identity()['value_heuristics']
    assert ident == f"to_dc: to: {vh.RULES['to']} | dc: {vh.RULES['dc']}"
    assert bots['to'].admission_identity()['value_heuristics'] == f"to: {vh.RULES['to']}"


# ------------------------------------------------------------------------------------------- local weights
def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_to_dc_planner_is_r17_with_dc_stacked():
    _local_weights()
    r17 = seat.make_planner(T15C, random.Random(7), base=TO_BASE)
    bot = seat.make_planner(T15C, random.Random(7), base=TO_DC_BASE)
    assert type(bot).__mro__[1] is vh.ValueHeuristicMixin and type(bot).__name__ == type(r17).__name__.replace('_to_', '_to_dc_', 1)
    assert [c.__name__ for c in type(bot).__mro__[2:]] == [c.__name__ for c in type(r17).__mro__[2:]]
    assert bot.VH == 'to_dc' and r17.VH == 'to' and bot.TA == 'value' and bot.cfg == r17.cfg and bot.model is r17.model
    assert bot.rng.getstate() == r17.rng.getstate() and bot.joint_sha256 == r17.joint_sha256
    assert bot.net.meta['npz_sha256'] == r17.net.meta['npz_sha256'] == seat.PINS[T15C][1]
    assert bot.admission_identity()['value_heuristics'].startswith('to_dc: to: ')


def test_to_dc_equals_r17_except_discards_which_follow_dc_in_native_lockstep():
    """Every seat plays R17 + DC; a shadow R17 planner per seat sees the same views. Non-discard actions are equal;
    discard actions are the 'dc' rule's (target fixed at the first discard step of the turn, then stepped toward)."""
    _local_weights()
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    counts = {'decisions': 0, 'discards': 0, 'flips': 0}
    for s in (173,):
        game = Game.new([f'value-swap-{i}' for i in range(4)], s)
        bots = [seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', TO_DC_BASE) for i in range(4)]
        shadow = [seat.make_planner(T15C, random.Random(s * 17 + i + 1), 'float64', TO_BASE) for i in range(4)]
        targets = {}
        while game.winner is None and game.turn < 1000:
            c = game.current
            view = Observation.for_policy(game, c, bots[c])
            action = bots[c].choose(view, c)
            served = shadow[c].choose(Observation.for_policy(game, c, shadow[c]), c)
            counts['decisions'] += 1
            if any(a['type'] == 'discard' for a in view.actions) and view.discard_remaining.get(c, 0) > 0:
                key = (view.turn, c)
                if key not in targets:
                    targets[key] = vh.dc_target(shadow[c], view, c)[0]
                assert action == vh.dc_action(view, c, targets[key]), (s, game.turn, c)
                counts['discards'] += 1
                counts['flips'] += action != served
            else:
                assert action == served, (s, game.turn, c, action, served)
            game.apply(c, action)
    assert counts['discards'] >= 4 and counts['flips'] >= 1, counts


def test_to_dc_off_equals_r16_in_native_self_play(monkeypatch):
    _local_weights()
    want = seat.traces(T15C, 173, 1, 'float64', base=seat.R16_BASE)
    monkeypatch.setattr(vh, 'ENABLED', False)
    assert seat.traces(T15C, 173, 1, 'float64', base=TO_DC_BASE) == want


# ------------------------------------------------------------------------------------------- arena
@needs_openhex
def test_to_dc_seat_is_healthy_and_counts_strictly(monkeypatch):
    _local_weights()
    from tools.openhex import arena
    row = arena.play_game(306, 2, [TO_DC, R16, R16, 'native:random'], max_actions=1500)[0]
    assert row['healthy'] and row['crash'] is None and sum(row['rejected']) == 0, row
    counted = row['diagnostics'][row['candidate_position']]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert row['reply_fallbacks'][row['candidate_position']] == 0
