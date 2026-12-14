"""Read-only counted events resume ``resource_estimates`` and fold bit for bit like plain dicts."""
import copy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import card_planner  # noqa: E402
from catan_ai.card_planner import resource_estimates  # noqa: E402
from catan_ai.engine import FrozenDict  # noqa: E402
from tests.test_openhex_counting import SEEDS, Matched, _bare_history, _discard_all, needs_openhex  # noqa: E402
from tools.openhex.counting import counted_events, counted_view, public_debts  # noqa: E402


def _bits(hands):
    return [{r: v.hex() for r, v in hand.items()} for hand in hands]


def _assert_same_fold(events):
    """``events`` (resumed from the fold cache when read-only) fold exactly like plain copies folded from scratch."""
    plain = copy.deepcopy(list(events))          # deep copies of read-only events are plain dicts
    assert not any(type(e) is FrozenDict for e in plain)
    want = _bits(resource_estimates(plain))
    assert _bits(resource_estimates(events)) == want
    assert _bits(resource_estimates(events)) == want   # a second call resumes from the stored state


@needs_openhex
@pytest.mark.parametrize('seed', SEEDS[:6])
def test_counted_events_are_read_only_reused_and_fold_identically(seed):
    m = Matched(seed)
    previous = {}
    resumed = 0
    for _ in range(400):
        if m.game.winner is not None:
            break
        m.step()
        if m.game.winner is not None:
            break
        seat = m.game.current
        _, view, _ = m.shell(seat)
        history = m.reads[seat]()
        events = counted_view(view, history).events
        pending = len(events) - len(history.events) if view.phase == 'discard' else 0
        shared = events[:len(events) - pending]
        assert all(type(e) is FrozenDict for e in shared)
        assert all(type(e) is dict for e in events[len(shared):])          # our pending discards stay plain
        assert [dict(e) for e in shared] == history.events[:len(shared)]   # same contents, same order
        before = previous.get(seat, ())
        # every event but the last one seen before is the identical object (so the fold resumes)
        assert all(a is b for a, b in zip(before[:-1], shared))
        if before and len(before) <= len(shared) and all(a is b for a, b in zip(before, shared)):
            resumed += 1
        previous[seat] = shared
        _assert_same_fold(events)
    assert resumed > 50


@needs_openhex
def test_pending_own_discards_after_a_concurrent_discard_fold_identically():
    """#451 (R14 ladder ``7488e74d560b461b``): another debtor discards between our state read and our event read;
    every per-card step of our discard sees read-only history plus a plain tail of our earlier choices, and
    each folds exactly like plain copies."""
    from tools.openhex.decide_counted import CountedBridge

    class Check:
        def __init__(self):
            self.views = []

        def choose(self, view, seat):
            _assert_same_fold(view.events)
            self.views.append(view.events)
            return view.actions[0]

    for seed in SEEDS:
        m = Matched(seed)
        for _ in range(400):
            if m.game.winner is not None:
                break
            if m.game.phase == 'discard' and len(m.game.discard_remaining) > 1:
                seat = m.game.current
                color = m.colors[seat]
                state = m.table.view(color)['state']
                _, view, _ = m.shell(seat)
                before = counted_view(view, m.reads[seat](), public_debts(state, color)).events
                for other in [s for s in m.game.discard_remaining if s != seat]:
                    _discard_all(m, other)
                assert len(m.reads[seat]().events) > len(before)   # the stream ran ahead of the state
                check = Check()
                source = (m.table.client(color).get_events, m.colors, m.board, color)
                bridge = CountedBridge(factory=lambda _seed, c=check: c, events_for=lambda _g, s=source: s)
                reply = bridge.decide(state, color, m.board, game_id='g')
                assert 'fallback' not in reply['card_counting'], reply['card_counting']
                owed = m.game.discard_remaining[seat]
                assert len(check.views) == owed >= 2
                for i, events in enumerate(check.views):
                    assert len(events) == len(before) + i
                    assert all(type(e) is FrozenDict for e in events[:len(before)])
                    assert all(type(e) is dict for e in events[len(before):])
                    assert events[-1]['action']['type'] == 'discard' or i == 0
                return
            m.step()
    pytest.fail('no several-debtor discard in the seed block')


def test_an_amended_last_event_is_refrozen():
    """``_add_to_last`` amends the last event after it may have been handed out: its copy is remade."""
    history = _bare_history(me=0, counts=(0, 0, 0, 0))
    history.events.append(dict(seat=0, action=dict(type='roll'), resource_deltas=[{}, {}, {}, {}],
                               counts=[0, 0, 0, 0], turn=0, phase='openhex'))
    first = history.frozen_events()
    history._add_to_last({0: {'wood': 2}}, 'roll')
    second = history.frozen_events()
    assert second[0] is not first[0] and second[0] == history.events[0]
    assert second[0]['resource_deltas'][0] == {'lumber': 2} and second[0]['counts'] == [2, 0, 0, 0]
    assert history.frozen_events()[0] is second[0]          # unchanged since: reused


def test_fold_cache_never_resumes_past_a_changed_event():
    """The cache resumes only over identical read-only objects; refreezing an event forces a full fold."""
    history = _bare_history(me=0, counts=(0, 0, 0, 0))
    history.events.append(dict(seat=0, action=dict(type='roll'), resource_deltas=[{'lumber': 1}, {}, {}, {}],
                               counts=[1, 0, 0, 0]))
    history.events.append(dict(seat=1, action=dict(type='roll'), resource_deltas=[{}, {'ore': 2}, {}, {}],
                               counts=[1, 2, 0, 0]))
    card_planner._FOLDS.clear()
    events = history.frozen_events()
    _assert_same_fold(events)
    history.events[-1]['resource_deltas'][1]['ore'] = 3
    history.events[-1]['counts'] = [1, 3, 0, 0]
    again = history.frozen_events()
    assert again[0] is events[0] and again[1] is not events[1]
    _assert_same_fold(again)

    class P:
        def __init__(self, n, hand=None):
            self.resource_count, self.resources = n, hand or {}

    from catan_ai.engine import RESOURCES, Resource
    hand = {r: 0 for r in RESOURCES}
    hand[Resource('lumber')] = 1

    class V:
        phase = 'actions'
        players = [P(1, hand), P(3), P(0), P(0)]
    assert counted_events(history, V)[1] is again[1]
