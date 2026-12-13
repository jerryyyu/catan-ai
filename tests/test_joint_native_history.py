"""Drive independent native and seat-filtered OpenHex histories from a shared board."""
from dataclasses import replace
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
pytest.importorskip('torch')

from catan_ai import hybrid_serving as hs  # noqa: E402
from catan_ai.card_planner import resource_estimates  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_events import reader  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_rank import RankedPlanner, screened_context  # noqa: E402
from tools.openhex.client import LocalTable, REFERENCE  # noqa: E402
from tools.openhex.decide import Bridge  # noqa: E402
from tools.openhex.state import reconstruct  # noqa: E402


def _unknown_opponents(view):
    """Mirror the arena hand snapshot on openings without trades or dev purchases."""
    own = view.players[view.seat].resources
    counts = [player.resource_count for player in view.players]
    deltas = [{r.value: own[r] if j == view.seat else count / len(own) for r in own}
              for j, count in enumerate(counts)]
    event = dict(seat=view.seat, action={'type': 'openhex_hands'}, counts=counts,
                 resource_deltas=deltas, turn=view.turn, phase='openhex',
                 turn_owner=view.seat, public_points=[0]*4, winner=None)
    return replace(view, events=(event,))


@pytest.mark.parametrize('seed', [172, *range(306, 323)])
def test_independent_histories(seed):
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('needs local OpenHex')
    if not all((hs.CHECKPOINTS / f'{stem}.npz').exists()
               for stem in ('u158', 'value_tiles_va_p1', 'value_tiles_va_t9', 'value_tiles_va_t12s')):
        pytest.skip('needs local release weights')
    table = LocalTable(seed)
    board = table.static_board()['board']
    streams = [reader(table.client(c), 'local', dice=True) for c in table.colors]
    game = Game.new(table.colors, seed)
    rng = random.Random(seed)
    bridge = Bridge()
    served = [hs.make_hybrid(hs.PRIMARY, random.Random(seed+i)) for i in range(4)]
    controls = [RankedPlanner(random.Random(seed+i), bot.model, hs.PICKER.copy(),
                              lambda i=i: streams[i]()[1]) for i, bot in enumerate(served)]
    baseline = [RankedPlanner(random.Random(seed+i), bot.model, hs.PICKER.copy(),
                              lambda i=i: streams[i]()[1]) for i, bot in enumerate(served)]
    histories = [None]*4
    reverse = [hs.make_hybrid(hs.PRIMARY, random.Random(seed+i), lambda i=i: histories[i])
               for i in range(4)]
    phases = set()
    decisions = 0
    differences = []
    for i in range(26):
        seat = game.current
        phases.add(game.phase)
        color = table.colors[seat]
        assert table.actors() == [color]
        shell, arena, ctx = reconstruct(table.view(color)['state'], color, board)
        if i == 0:
            game.board, game.robber_tile = shell.board, shell.robber_tile
        native = Observation.from_game(game, seat)
        original = arena
        arena = replace(arena, events=streams[seat]()[1])
        left = joint_inputs(screened_context(native))
        right = joint_inputs(arena)
        # Compare the semantic sequence too, since token hashes can collide.
        def public(events):
            return [(e['seat'], e['action'], e.get('rolled')) for e in events]
        assert public(native.events) == public(arena.events)
        assert left['history'] == right['history'], (i, native.events[-1:], arena.events[-1:])
        assert left['actions'] == right['actions'], i
        assert left['graph'] == right['graph'], (i, native.turn, arena.turn)
        if game.phase == 'actions':
            decisions += 1
            control = controls[seat]
            for name in ('_prior_scores', '_beam_scores'):
                expected = getattr(control, name)(arena, arena.actions)
                assert getattr(served[seat], name)(native, native.actions) == expected
            actual = served[seat].choose(native, seat)
            reference = baseline[seat].choose(original, seat)
            # Keep the same independently read policy stream. Intervene only on the
            # planner's synthetic resource deltas, using the viewer's own history.
            last = original.events[-1]
            assert last['action']['type'] == 'openhex_hands'
            estimates = resource_estimates(native.events)
            deltas = [{r.value: n for r, n in hand.items()} for hand in estimates]
            adjusted = replace(original, events=(*original.events[:-1], dict(last, resource_deltas=deltas)))
            matched = control.choose(adjusted, seat)
            if actual != reference:
                differences.append((i, actual['type'], reference['type']))
            # Reverse intervention. Keep native history for both learned policy
            # calls and provide only the public totals to the planner.
            histories[seat] = native.events
            proxy = _unknown_opponents(native)
            assert len(original.events) == 1
            assert resource_estimates(proxy.events) == resource_estimates(original.events)
            assert reverse[seat].choose(proxy, seat) == reference
            assert actual == matched
            assert native.setup_index == 8 and arena.setup_index == 0
            # Fixed trajectory: compare the recommendations without feeding either
            # proposal into the subsequent observations.
            action = next(a for a in native.actions if a['type'] == 'end_turn')
        else:
            action = rng.choice(native.actions)
        wire = bridge._translate(action, shell, None, seat, ctx)['action']
        assert table.submit(color, wire)['success']
        if action['type'] == 'roll':
            dice = table.view(color)['state']['dice']
            rolls = iter([dice['die1'], dice['die2']])
            game.rng.randint = lambda a, b, rolls=rolls: next(rolls)
        if action['type'] == 'steal':
            # Match stochastic outcomes using only the acting player's post-steal hand.
            _, after, _ = reconstruct(table.view(color)['state'], color, board)
            stolen, = [r for r, count in after.players[seat].resources.items()
                       if count > native.players[seat].resources[r]]
            game.rng.choice = lambda cards, stolen=stolen: cards[cards.index(stolen)]
        game.apply(seat, action)
    assert {'setup_settlement', 'setup_road', 'roll', 'actions'} <= phases
    # Characterization of the pinned release, not a requirement for future trade models.
    print('DIFF', seed, decisions, differences)
    if seed in (172, 306):
        assert differences == [(i, 'offer_trade', 'offer_trade') for i in {172: [17, 23], 306: [21]}[seed]]
    if seed == 308:
        assert (19, 'offer_trade', 'end_turn') in differences
    if seed == 311:
        assert (19, 'build_road', 'build_road') in differences
    if seed == 172:
        assert {'robber', 'steal'} <= phases
