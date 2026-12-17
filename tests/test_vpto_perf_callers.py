"""Offline counted snapshot shortcut must never affect driver records or fallback."""
import pytest

from scripts.vpto_perf_callers import counted_seat
from tools.openhex.client import REFERENCE, LocalTable
from tools.openhex.decide_counted import policy_seat


def test_reject_external_client():
    with pytest.raises(TypeError, match='LocalClient'):
        counted_seat('test', client=object(), color='red', seed=1, factory=None)


needs_table = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs OpenHex')


def seat(make):
    table = LocalTable(172)
    me = table.actors()[0]
    calls = []

    class Inner:
        def choose(self, view, actor):
            calls.append((actor, view.events, view.actions))
            return view.actions[0]

    driver = make('test', client=table.client(me), color=me, seed=1, factory=lambda seed: Inner())
    other = next(c for c in table.colors if c != me)
    driver.answers.update({(1, other): True, (2, other): False})
    return driver, calls


@needs_table
def test_keep_tally_and_counted_view(monkeypatch):
    from tools.openhex import state
    original = state.synthetic_events
    sizes = []

    def traced(*args, **kw):
        events = original(*args, **kw)
        sizes.append(len(events))
        return events

    monkeypatch.setattr(state, 'synthetic_events', traced)

    def play(make):
        driver, calls = seat(make)
        records = []
        driver._record = lambda name, data: records.append((name, data))
        assert list(driver.trade_answers().values()) == [[1, 2]]
        driver.step()
        decisions = [row for name, row in records if name == 'decisions.jsonl']
        assert decisions[0]['trade_answers'] == driver.trade_answers()
        assert calls and not driver.bridge.counting_fallbacks
        return calls, driver.bridge.diagnostics, driver.trade_answers(), driver.landed

    assert play(policy_seat) == play(counted_seat)
    assert sizes == [3, 1]


@needs_table
def test_no_snapshot_fallback():
    driver, calls = seat(counted_seat)
    policy = driver.bridge.policy_for(driver.game_id)

    def decide():
        snapshot = driver.fetch()
        return driver.bridge.decide(snapshot['state'], snapshot['your_color'], driver.board(),
                                    game_id=driver.game_id, trade_answers=driver.trade_answers())

    policy.strict = False
    with pytest.raises(RuntimeError, match='strict counted'):
        decide()
    policy.strict = True

    def fail():
        raise OSError('stream unavailable')
    policy.read = fail
    with pytest.raises(OSError, match='stream unavailable'):
        decide()
    assert not calls
