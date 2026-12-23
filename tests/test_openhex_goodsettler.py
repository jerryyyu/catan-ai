"""Seat isolation and regressions. The integration tests use local dependencies only."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex.client import REFERENCE  # noqa: E402
from tools.openhex.goodsettler import HOME, request  # noqa: E402
from tools.openhex.state import SnapshotError  # noqa: E402


def test_only_seat_visible_cards_cross_boundary():
    me = dict(color='red', hand={'wood': 2})
    other = dict(color='white', handSize=2, devCardCount=1, hand={'ore': 2}, devCards={'knight': 1},
                 devCardsBoughtThisTurn={'knight': 1}, private_marker=42)
    state = dict(players=[me, other], devCardDeck=dict(remaining=12, cards=['monopoly']))
    def view():
        return request('a', 'red', state, {}, 'turn')['view']
    before = view()
    assert before['players'][0]['hand'] == me['hand']
    assert before['players'][1] == dict(color='white', handSize=2, devCardCount=1)
    assert before['devCardDeck'] == dict(remaining=12)
    other.update(hand={'brick': 2}, devCards={'roadBuilding': 1})
    assert view() == before
    del other['handSize']
    with pytest.raises(SnapshotError):
        view()


@pytest.mark.skipif(not (HOME / '.venv/bin/python').exists(), reason='requires local GoodSettler')
def test_counter_probe_updates_only_trial_and_checks_terms():
    subprocess.run([HOME / '.venv/bin/python', '-I', '-c', """
import sys
sys.path.append('.')
from tools.openhex.goodsettler_worker import Game, ACCEPT, DECLINE, counter, same_action, build_counter, network_observation
import numpy as np
g = Game(1)
from types import SimpleNamespace
before = g.observation(0)
mask = g.compute_mask()
flat = network_observation(g, 0, SimpleNamespace(variant='uniform'))
assert np.allclose(flat[1037:1042], before[1037:1042].sum() / 5)
assert np.array_equal(flat[:1037], before[:1037]) and np.array_equal(flat[1042:], before[1042:])
assert np.array_equal(g.observation(0), before) and np.array_equal(g.compute_mask(), mask)
assert np.array_equal(network_observation(g, 0, SimpleNamespace(variant='build')), before)
g.compute_mask = lambda: {ACCEPT: True}
g._state[g.O['player_handsize'] + 1] = 3
g._state[g.O['trade_give'] + 2] = 1
Game.observation = lambda self, pov: self.trade_give
class Policy:
    def logits(self, obs, hidden):
        assert sum(obs) == 2
        return {ACCEPT: obs[0], DECLINE: 0.5}, None
t = dict(tradeId=1, proposer='blue', offering={'sheep': 1}, requesting={'ore': 1})
a = counter(Policy(), g, None, t, {}, 'red', {'red': 0, 'blue': 1})
assert a['counterTo'] == 1 and a['requesting'] == {'sheep': 1, 'brick': 1}
assert sum(g.trade_give) == 1
assert not same_action(a, dict(a, counterTo=2))
view = dict(players=[dict(color='red', hand=dict(brick=1, sheep=1, ore=4, wheat=1))], board={})
# Both a wood for settlement and a wheat for city work. Prefer the city.
assert build_counter(t, view, 'red')['requesting'] == {'sheep': 1, 'wheat': 1}
assert build_counter(dict(t, counterTo=3), view, 'red') is None
view['board']['cities'] = [dict(player='blue')] * 4
assert build_counter(t, view, 'red') is None
view['board'] = {}
view['players'][0]['hand'] = {'wood': 1}
assert build_counter(t, view, 'red') is None
assert same_action(a, dict(a, offering={'ore': 1, 'wood': 0}))
"""], check=True, cwd=ROOT)


@pytest.mark.skipif(not REFERENCE.exists() or not (HOME / 'weights/model.safetensors').exists(),
                    reason='requires local weights and reference engine')
def test_offline_repeatable():
    from tools.openhex.arena import play_game
    specs = ['plugin:tools.openhex.goodsettler:make:uniform'] * 4
    a, b = [play_game(42, 0, specs)[0] for _ in range(2)]
    for row in (a, b):
        assert row['healthy'] and not row['truncated']
        assert not any(row['rejected'])
    assert (a['vp'], a['actions'], a['turns']) == (b['vp'], b['actions'], b['turns'])


@pytest.mark.skipif(not (HOME / '.venv/bin/python').exists(), reason='requires local GoodSettler')
def test_replay_reuses_only_matching_inputs_within_one_request():
    subprocess.run([HOME / '.venv/bin/python', '-I', '-c', """
import sys
sys.path.append('.')
import numpy as np
from tools.openhex.goodsettler_worker import _ReplayPolicy, _placeholder_cards, _apportion

for n in range(256):
    assert _placeholder_cards(n) == _apportion([1] * 5, n)

class Counting:
    calls = 0
    def logits(self, obs, hidden):
        self.calls += 1
        return self.calls, object()

net = Counting()
pair = _ReplayPolicy(net)
h = object()
x = np.zeros(1084, dtype=np.float32)
first = pair.logits(x, h)
second = pair.logits(x, first[1])
assert pair.logits(x.copy(), h) is first
assert pair.logits(x.copy(), first[1]) is second
assert net.calls == 2
x[1] = 1
assert pair.logits(x, first[1])[0] == 3
x[1] = 0
assert pair.logits(x, object())[0] == 4
assert _ReplayPolicy(net).logits(x, h)[0] == 5
"""], check=True, cwd=ROOT)
