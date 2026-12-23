"""Which moment of a turn a value row stands for: the codes shared by training (``td_actions``) and the seat (``r23_actions``).

Every row of the served net was the end of the seat's own turn, written with the phase "actions". A row met inside a turn
must look different, or "my turn is over" and "I can still build" are the same input. The phase columns have room:

    END    "actions"                       the turn is over (as every served row; plan ends stay this)
    ACT    "actions" + "trade_response"    the seat's own turn, it may still act
    WAIT   none                            another seat's turn, nothing to decide
    any other phase: its own column, as ``encoding_v3`` writes it (roll, discard, robber, steal, free roads, a reply)
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

END, ACT, WAIT, ROBBER = ('actions',), ('actions', 'trade_response'), (), ('robber',)


@lru_cache(maxsize=1)
def columns():
    """(phase columns by name, pending-offer columns, one slice) of an encoder-v3 row."""
    import encoding_v3 as ev3
    at = ev3.XG0
    return ({p: at + ev3.G_PHASE + i for i, p in enumerate(ev3.PHASES)},
            slice(at + ev3.G_PROPOSER, at + ev3.G_WANT + 5))


def pose(rows, code):
    """``rows`` [n, 1797 or more] with the phase columns set to ``code`` and no pending offer (in place)."""
    phase, offer = columns()
    rows[:, list(phase.values())] = 0
    rows[:, offer] = 0
    for p in code:
        rows[:, phase[p]] = 1
    return rows


@lru_cache(maxsize=4)
def posed_net_class(base):
    """A serving net (``tiles_value_v3.V3ServingNet`` or its belief-filled class) that can write rows for another moment
    than the end of a turn: inside ``posing({seat: code})``, each named seat's rows carry its code.

    With ``middle`` set, that other net (``TilesValueNetV3``) scores everything inside ``posing`` and nothing outside it.
    A decision's options and its "do nothing" are always scored in one ``posing`` block, so the two nets' values never
    meet in one comparison; a row of a seat that ``posing`` does not name is refused while ``middle`` scores."""

    class PosedServingNet(base):
        _codes = None
        middle = None

        @contextmanager
        def posing(self, codes):
            if self._codes is not None:
                raise RuntimeError('posing is already set')
            rows, inner = self.rows, self.inner
            try:   # a refused entry must leave the served net and its rows as they were, too
                self._codes = codes
                self.rows = self._posed(rows, self.view.seat)
                if self.middle is not None:
                    self.inner = self.middle
                yield self
            finally:
                self._codes, self.rows, self.inner = None, rows, inner

        def _posed(self, rows, seat):
            code = self._codes.get(seat)
            if code is None and self.middle is not None:
                raise RuntimeError(f'seat {seat} has no moment in a decision of the middle net')
            return rows if code is None else lambda v2: pose(rows(v2), code)

        @contextmanager
        def seat_rows(self, seat):
            with super().seat_rows(seat):
                if self._codes is not None:   # ``super`` puts the previous rows back
                    self.rows = self._posed(self.rows, seat)
                yield self

    return PosedServingNet
