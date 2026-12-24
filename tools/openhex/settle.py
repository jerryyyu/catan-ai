"""The ladder daemon's seat driver: a trade answer the server failed with HTTP 500 is settled by reading the game.

``client.SeatDriver`` waits out the server's whole 60 s request bound after any write whose outcome is unknown. In
catanai-r24's first 25 ladder games all 65 such writes were HTTP 500 replies to ``acceptTrade`` / ``rejectTrade``, and
none had taken effect. ``QuickSettleDriver`` reads the state about 1 s and 3 s after such a reply instead:

* our answer shows on the offer: it landed;
* the offer is gone: nothing is left to answer (trade ids are never reused, so a late answer is refused);
* the offer stands without our answer at both reads: send THE SAME answer again. If that is refused, read once more, and
  wait out the first write's window unless our answer shows or the offer is gone.

Sending the same answer again is safe however late the first one lands: one transaction wins and the server refuses the
other ("Already accepted" / "Already rejected"). A new decision would not be safe, since a later answer replaces an
earlier one, so the driver never decides afresh here.

Everything else keeps the full wait: every other move (a late ``buyDevCard``, ``tradeWithBank`` or ``endTurn`` would act a
second time, or in our next turn, and no read can rule that out), a reply that never came, 502/503/504 (the platform
answered, not the server's code), a failed read, and an answer still unsettled after ``RESENDS`` repeats. Arenas and local
games keep ``client.SeatDriver``, whose source is pinned (``catan_ai.hybrid_serving.DEPENDENCIES``).
"""
from __future__ import annotations

import time

from .client import SeatDriver, _find_trade

IDENTITY = 'openhex-quick-settle-v1'
ANSWERS = ('acceptTrade', 'rejectTrade')
READS_S = (1.0, 3.0)  # seconds after the failed reply
RESENDS = 2


class QuickSettleDriver(SeatDriver):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.stats.update(quick_settled=0, quick_resent=0)

    def submit(self, action: dict, duration_ms: int | None = None) -> dict:
        if action.get('type') not in ANSWERS:
            return super().submit(action, duration_ms)
        self.stats['submitted'] += 1
        failed = False
        for attempt in range(RESENDS + 1):
            result = self._post(action, duration_ms)
            if result.get('success'):
                self._settle_until = 0.0  # a repeat that landed: the first answer, if it still comes, is refused
                self.landed.append(action)
                return result
            if not result.get('ambiguous'):
                if not failed:
                    return result  # a plain refusal of the only write sent
                # A refused repeat says nothing about the first write (Codex HOLD @3d66af3, #676): unless the game shows
                # our answer or no offer, wait out its window, and never let the caller decide on another answer before.
                where = self._where(action)
                if where in ('landed', 'gone'):
                    return self._settled(where, action, result)
                result = {**result, 'success': None, 'ambiguous': True}
                break
            failed = True
            self.stats['ambiguous_writes'] += 1
            lost = time.time()
            self._settle_until = lost + self.settle_s  # kept if a read is interrupted or the reads settle nothing
            if not str(result.get('error', '')).startswith('HTTP 500'):
                break
            self.log(f'HTTP 500 on {action}: reading the game to settle it')
            where = None
            for after in READS_S:
                self.client.sleep(max(0.0, lost + after - time.time()))
                where = self._where(action)
                if where != 'open':
                    break
            if where in ('landed', 'gone'):
                return self._settled(where, action, result)
            if where is None:
                break
            if attempt < RESENDS:
                self.stats['quick_resent'] += 1
        self.log(f'unsettled write, waiting up to {self.settle_s} s: {action}')
        self._settle()
        return result

    def _post(self, action: dict, duration_ms: int | None) -> dict:
        """One POST with the journal rows ``SeatDriver.submit`` writes around it, so a replacement driver sees it."""
        self.seq += 1
        self._record('submits.jsonl', {'pending': True, 'seq': self.seq, 'action': action, 'sent_at': time.time()})
        result = self.client.submit_action(self.game_id, action, duration_ms)
        ambiguous = bool(result.get('ambiguous'))
        if ambiguous:
            result = {**result, 'success': None}
        self._record('submits.jsonl', {'seq': self.seq, 'action': action, 'success': result.get('success'),
                                       'error': result.get('error'), 'ambiguous': ambiguous})
        return result

    def _where(self, action: dict) -> str | None:
        """'landed', 'gone' or 'open' for our answer in the state now; None when the state cannot be read."""
        try:
            gs = self.fetch()
            state, me = gs['state'], gs['your_color']
        except Exception as exc:  # noqa: BLE001 (an unreadable game settles nothing: the full wait follows)
            self.log(f'settling read failed: {type(exc).__name__}: {exc}')
            return None
        trade = _find_trade(state, action['tradeId'])
        if trade is None:
            return 'gone'
        mine = 'accepting' if action['type'] == 'acceptTrade' else 'rejected'
        return 'landed' if me in trade.get(mine, []) else 'open'

    def _settled(self, where: str, action: dict, result: dict) -> dict:
        self._settle_until = 0.0
        self.stats['quick_settled'] += 1
        if where == 'landed':
            self.landed.append(action)
            return {**result, 'success': True, 'ambiguous': False}
        return {**result, 'success': None, 'ambiguous': True}  # nothing to answer: the caller re-reads the state
