"""tools/openhex/settle.py: a trade answer that got HTTP 500 is settled by reading the game; everything else waits 65 s."""
import json
from types import SimpleNamespace

import pytest

from tools.openhex import client as client_module, settle
from tools.openhex.client import SERVER_SETTLE_S, SeatDriver
from tools.openhex.settle import QuickSettleDriver

ACCEPT, REJECT = {'type': 'acceptTrade', 'tradeId': 7}, {'type': 'rejectTrade', 'tradeId': 7}
OTHER = {'acceptTrade': 'rejected', 'rejectTrade': 'accepting'}
MOVES = [{'type': 'rollDice'}, {'type': 'endTurn'}, {'type': 'buyDevCard'}, {'type': 'confirmTrade', 'tradeId': 7},
         {'type': 'cancelTrade', 'tradeId': 7}, {'type': 'tradeWithBank', 'offering': {'ore': 4}, 'requesting': {'wood': 1}},
         {'type': 'proposeTrade', 'offering': {'ore': 1}, 'requesting': {'wood': 1}}]


class Server:
    """One offer by blue under the reference engine's answer rules. ``faults`` lists, per POST, (error, seconds until the
    write lands or None); a POST past the list is answered at once. ``closes``: when the offer goes away."""

    def __init__(self, faults, closes=None, unreadable=()):
        self.now, self.faults, self.closes, self.unreadable = 0.0, list(faults), closes, unreadable
        self.trade = {'tradeId': 7, 'proposer': 'blue', 'counterTo': None, 'offering': {'ore': 1},
                      'requesting': {'wood': 1}, 'accepting': [], 'rejected': []}
        self.late, self.posts, self.reads, self.landed, self.log = [], [], [], [], []

    def advance(self):
        for item in sorted((x for x in self.late if x[0] <= self.now), key=lambda x: x[0]):
            self.late.remove(item)
            self.apply(item[1], item[0])

    def apply(self, action, at):
        error, kind = None, action['type']
        if kind in OTHER:
            mine = 'accepting' if kind == 'acceptTrade' else 'rejected'
            if self.closes is not None and at >= self.closes:
                error = 'Trade not found'
            elif 'red' in self.trade[mine]:
                error = 'Already answered'
            else:
                other = self.trade[OTHER[kind]]
                other[:] = [c for c in other if c != 'red']
                self.trade[mine].append('red')
        if error is None:
            self.landed.append(action)
        self.log.append({'bot_id': 'us', 'action': action, 'success': error is None})
        return {'success': error is None, 'error': error, 'events': []}

    def get_state(self, game_id):
        self.advance()
        self.reads.append(self.now)
        if len(self.reads) in self.unreadable:
            raise RuntimeError('HTTP 500')
        gone = self.closes is not None and self.now >= self.closes
        return {'game': {'status': 'active', 'players': [{'color': 'red', 'botId': 'us'}]}, 'your_color': 'red',
                'state': {'currentPlayer': 'blue', 'dice': {'die1': 1, 'die2': 2}, 'players': [],
                          'trades': [] if gone else [json.loads(json.dumps(self.trade))]}}

    def get_board(self, game_id):
        return {'board': {}}

    def submit_action(self, game_id, action, duration_ms=None):
        self.advance()
        self.posts.append((self.now, action))
        if not self.faults:
            return self.apply(action, self.now)
        error, lands = self.faults.pop(0)
        if lands is not None:
            self.late.append((self.now + lands, action))
        return {'success': None, 'ambiguous': True, 'error': error, 'events': []}

    def action_log(self, game_id):
        return list(self.log)

    def sleep(self, seconds):
        self.now += seconds


class Bridge:
    def __init__(self, action):
        self.action, self.calls = action, 0

    def decide(self, *args, **kw):
        self.calls += 1
        return {'action': self.action, 'engine_action': {'type': 'x'}, 'think_ms': 1}

    def end_game(self, game_id):
        pass


@pytest.fixture
def play(monkeypatch, tmp_path):
    def run(server, action, cls=QuickSettleDriver, record=False):
        clock = SimpleNamespace(time=lambda: server.now)
        monkeypatch.setattr(settle, 'time', clock)
        monkeypatch.setattr(client_module, 'time', clock)
        driver = cls(server, Bridge(action), 'g', record_dir=tmp_path if record else None, log=lambda *a: None)
        return driver
    return run


@pytest.mark.parametrize('answer', [ACCEPT, REJECT])
@pytest.mark.parametrize('lands, posts, by', [
    (None, 2, 3.0),   # never took effect (all 65 seen live): repeated after the second read
    (0.5, 1, 1.0),    # took effect before the first read
    (2.0, 1, 3.0),    # lands between the two reads
    (3.5, 2, 3.0),    # lands after both reads and after the repeat
    (30.0, 2, 3.0),   # much later
])
def test_a_failed_answer_is_settled_in_seconds_and_counts_once(play, answer, lands, posts, by):
    server = Server([('HTTP 500 {}', lands)])
    driver = play(server, answer)
    assert driver.step() == 'acted'
    assert server.now == by and len(server.posts) == posts
    assert {a['type'] for _, a in server.posts} == {answer['type']} and driver.bridge.calls == 1
    server.now = 100.0
    server.advance()  # whatever was still in flight lands now
    mine = 'accepting' if answer is ACCEPT else 'rejected'
    assert server.trade[mine] == ['red'] and server.trade[OTHER[answer['type']]] == []
    assert server.landed == [answer] and driver.landed == [answer]
    assert driver.answered == {7} and driver.stats['answers'] == 1 and driver.stats['rejected'] == 0
    assert driver._settle_until == 0.0 and driver.stats['ambiguous_writes'] == 1
    assert driver.step() == 'waiting' and driver.audit()['timeouts_max'] == 0


@pytest.mark.parametrize('answer', [ACCEPT, REJECT])
def test_the_first_answer_landing_just_before_the_repeat_is_not_a_refusal(play, answer):
    server = Server([('HTTP 500 {}', 3.0)])
    driver = play(server, answer)
    read = server.get_state

    def before_landing(game_id):  # both reads see the offer open; the late write lands between the read and the repeat
        held, server.late = server.late, []
        try:
            return read(game_id)
        finally:
            server.late = held
    server.get_state = before_landing
    refused = server.submit_action

    def submit(*args, **kw):
        out = refused(*args, **kw)
        if len(server.posts) == 2:
            assert out['error'] == 'Already answered'
            server.get_state = read
        return out
    server.submit_action = submit
    driver.step()
    assert server.landed == [answer] == driver.landed and driver.stats['rejected'] == 0 and driver.answered == {7}


@pytest.mark.parametrize('closes, by, posts', [(0.5, 1.0, 1), (2.0, 3.0, 1), (3.0, 3.0, 1)])
def test_an_offer_that_has_gone_is_dropped(play, closes, by, posts):
    server = Server([('HTTP 500 {}', 20.0)], closes=closes)
    driver = play(server, REJECT)
    driver.step()
    assert server.now == by and len(server.posts) == posts and driver.stats['rejected'] == 0
    assert driver.stats['defaults'] == 0 and driver.landed == [] and driver._settle_until == 0.0
    server.now = 100.0
    server.advance()
    assert server.landed == []  # a late answer to a closed offer is refused


@pytest.mark.parametrize('move', MOVES, ids=lambda m: m['type'])
@pytest.mark.parametrize('lands', [None, 2.0, 30.0])
def test_every_other_move_keeps_the_full_wait_and_is_sent_once(play, move, lands):
    server = Server([('HTTP 500 {}', lands)])
    result = play(server, move).submit(move)
    assert server.now == SERVER_SETTLE_S and len(server.posts) == 1 and server.reads == []
    assert result['ambiguous'] and result['success'] is None


@pytest.mark.parametrize('error', ['TimeoutError: lost reply', 'URLError: reset', 'HTTP 502 {}', 'HTTP 503 {}', 'HTTP 504 {}'])
def test_an_answer_with_no_reply_from_the_server_keeps_the_full_wait(play, error):
    server = Server([(error, 40.0)])
    result = play(server, ACCEPT).submit(ACCEPT)
    assert server.now >= SERVER_SETTLE_S and len(server.posts) == 1 and server.reads == [] and result['success'] is None


def test_an_unreadable_game_keeps_the_full_wait(play):
    server = Server([('HTTP 500 {}', None)], unreadable=(1,))
    driver = play(server, REJECT)
    driver.submit(REJECT)
    assert SERVER_SETTLE_S <= server.now <= SERVER_SETTLE_S + 1 and len(server.posts) == 1 and driver._settle_until == 0.0


def test_repeats_are_bounded_and_end_in_the_full_wait(play):
    server = Server([('HTTP 500 {}', None)] * 9)
    driver = play(server, REJECT)
    result = driver.submit(REJECT)
    assert [t for t, _ in server.posts] == [0.0, 3.0, 6.0] and result['success'] is None
    assert 6 + SERVER_SETTLE_S <= server.now <= 7 + SERVER_SETTLE_S and driver.stats['ambiguous_writes'] == 3


@pytest.mark.parametrize('unreadable', [(), (4,)], ids=['still open', 'read fails'])  # read 4 follows the refusal
@pytest.mark.parametrize('answer', [ACCEPT, REJECT])
def test_a_refused_repeat_never_leads_to_another_answer_while_the_first_is_in_flight(play, answer, unreadable):
    # Codex HOLD @3d66af3: the repeat got a 429 while the first answer was still to land at 30 s, and the driver went on to
    # send the opposite answer, which the late one then replaced.
    server = Server([('HTTP 500 {}', 30.0)], unreadable=unreadable)
    send = server.submit_action

    def limited(game_id, action, duration_ms=None):
        if len(server.posts) == 1:
            server.advance()
            server.posts.append((server.now, action))
            return {'success': False, 'error': 'HTTP 429 {}', 'events': []}
        return send(game_id, action, duration_ms)
    server.submit_action = limited
    driver = play(server, answer)
    opposite = REJECT if answer is ACCEPT else ACCEPT
    decide = driver.bridge.decide
    driver.bridge.decide = lambda *a, **kw: dict(decide(*a, **kw), action=opposite if kw['banned'] else answer)
    assert driver.step() == 'acted'
    assert server.now >= SERVER_SETTLE_S and [a for _, a in server.posts] == [answer, answer]
    assert driver.bridge.calls == 1 and driver.stats['rejected'] == driver.stats['defaults'] == 0
    assert driver.step() == 'waiting' and server.landed == [answer] and driver._settle_until == 0.0


def test_a_plain_refusal_and_a_plain_success_are_unchanged(play):
    for faults, closes in (([], None), ([], 0.0)):
        got = []
        for cls in (SeatDriver, QuickSettleDriver):
            server = Server(faults, closes=closes)
            driver = play(server, REJECT, cls)
            got.append((driver.submit(REJECT), driver.landed, server.now, driver.stats['rejected']))
        assert got[0] == got[1]


def test_a_restart_during_the_reads_waits_a_full_window(play, tmp_path):
    server = Server([('HTTP 500 {}', None)])
    driver = play(server, REJECT, record=True)
    server.sleep = lambda s: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        driver.step()
    rows = [json.loads(x) for x in (tmp_path / 'submits.jsonl').read_text().splitlines()]
    assert rows[0]['pending'] and rows[1]['ambiguous'] and len(rows) == 2
    resumed = play(server, REJECT, record=True)
    assert resumed._settle_until == SERVER_SETTLE_S and resumed.seq == 1


def test_only_the_ladder_daemon_uses_it():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'scripts'))
    import openhex_daemon
    assert openhex_daemon.SeatDriver is QuickSettleDriver
    users = [p.name for p in [*root.glob('scripts/**/*.py'), *root.glob('tools/**/*.py'), *root.glob('src/**/*.py')]
             if 'openhex.settle' in p.read_text() or 'from .settle' in p.read_text()]
    assert users == ['openhex_daemon.py']
