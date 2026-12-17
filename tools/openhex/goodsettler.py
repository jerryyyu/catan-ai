"""Offline four-seat OpenHex adapter. One isolated CPU worker per arena process."""
import atexit
import functools
import json
import os
from pathlib import Path
import select
import subprocess
import time
import uuid

from .state import pending_decision, public_view

HOME = Path(__file__).resolve().parents[2] / 'runs/external/good-settler'
SOURCE = '4242928e2deba104fbcba6a7f01c069d6bb9ec54'
WEIGHTS = '3750c35be178cdac7cd15d375d4a4477984f6f597a85174d85b68bffc8e85c07'


class Worker:
    def __init__(self):
        def git(*args):
            return subprocess.check_output(['git', '-C', HOME / 'src', *args], text=True).strip()
        if git('rev-parse', 'HEAD') != SOURCE or git('status', '--porcelain'):
            raise RuntimeError('unexpected GoodSettler source')
        self.owner = os.getpid()
        env = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        env.pop('GOODSETTLER_ENGINE_LIB', None)
        self.proc = subprocess.Popen(
            [HOME / '.venv/bin/python', '-I', '-u', Path(__file__).with_name('goodsettler_worker.py'),
             HOME / 'weights', WEIGHTS], text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            env=env)
        atexit.register(self.close)
        self.identity = dict(self.call({'op': 'probe'}), source=SOURCE)
        if self.identity['threads'] != 1 or self.identity['weights_sha256'] != WEIGHTS:
            self.close()
            raise RuntimeError('unexpected GoodSettler runtime')

    def close(self):
        if self.owner == os.getpid() and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def call(self, request):
        self.proc.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
        self.proc.stdin.flush()
        if not select.select([self.proc.stdout], [], [], 60)[0]:
            self.close()
            raise TimeoutError('GoodSettler worker timed out')
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError('GoodSettler worker exited')
        reply = json.loads(line)
        if 'error' in reply:
            raise RuntimeError(reply['error'])
        return reply['result']


@functools.cache
def runtime(pid):
    return Worker()


def request(gid, color, state, board, mode, trade_id=None):
    view = public_view(state, color)
    view = {k: view[k] for k in ('players', 'board', 'currentPlayer', 'turnNumber', 'turnOrder', 'trades',
                                  'pendingAction', 'bank', 'dice', 'isSetupPhase', 'playedDevCardThisTurn',
                                  'longestRoadPlayer', 'largestArmyPlayer', 'devCardDeck') if k in view}
    view['devCardDeck'] = {'remaining': view['devCardDeck']['remaining']}
    return dict(op='decide', id=gid, color=color, view=view, board=board, mode=mode, trade_id=trade_id)


class Seat:
    def __init__(self, client, color, worker, online=False):
        self.online = online
        self.answered = set()
        self.client, self.color, self.worker = client, color, worker
        self.gid = uuid.uuid4().hex
        self.board = None
        self.board_sent = False
        self.stats = dict(errors=0, decisions=0, actions=0, native_fallbacks=0)
        self.poll_ms, self.upstream_ms = [], []

    def step(self):
        reply = self.client.get_state(self.gid)
        if reply['game']['status'] != 'active':
            return 'over'
        state = reply['state']
        decision, offer = pending_decision(state, self.color, self.answered)
        if not decision:
            return 'waiting'
        if self.board is None:
            self.board = self.client.get_board(self.gid)['board']
        mode = 'respond' if offer else 'turn'
        if decision == 'actions':
            offer = next((t for t in state.get('trades') or [] if t['proposer'] == self.color), None)
            if offer:
                mode = 'confirm'
        start = time.perf_counter()
        try:
            # The worker keeps the board map from a game's first request; later requests omit the board.
            req = request(self.gid, self.color, state, None if self.board_sent else self.board, mode,
                          offer['tradeId'] if offer else None)
            self.board_sent = True
            result = self.worker.call(dict(req, online=self.online))
            self.poll_ms.append((time.perf_counter() - start) * 1000)
            self.upstream_ms.append(result['upstream_ms'])
            self.stats['decisions'] += 1
            self.stats['native_fallbacks'] += result['fallbacks']
            action = result['action']
            outcome = self.client.submit_action(self.gid, action)
            if not outcome['success']:
                raise RuntimeError(f'GoodSettler {action} rejected: {outcome["error"]}')
        except Exception:
            self.stats['errors'] += 1
            raise
        self.stats['actions'] += 1
        if decision == 'trade_response':
            self.answered.add(offer['tradeId'])
        elif action['type'] == 'proposeTrade':
            self.client.sleep(1)
        return 'acted'

    def close(self):
        if self.board is not None and self.worker.proc.poll() is None:
            self.worker.call(dict(op='close', id=self.gid))

    def arena_diagnostics(self):
        return dict(**self.stats, runtime=self.worker.identity, poll_ms=self.poll_ms, upstream_ms=self.upstream_ms)


def make(*, client, color, seed, arg=None):
    if arg not in (None, 'online', 'rules', 'build', 'uniform'):
        raise ValueError('unknown GoodSettler option')
    return Seat(client, color, runtime(os.getpid()), arg)
