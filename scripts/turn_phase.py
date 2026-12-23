"""Which moment of a turn a value row stands for: codes shared by the turn net's training (#662) and by ``two_nets``.

Every row the plan net learned from was the end of the seat's own turn, written with the phase "actions". A row met inside
a turn must look different, or "my turn is over" and "I can still build" are the same input. The phase columns have room:

    END    "actions"                       the turn is over (every plan-net row)
    ACT    "actions" + "trade_response"    the seat's own turn, it may still act
    WAIT   none                            another seat's turn, nothing to decide
    OPEN   "setup_road"                    setup: our settlement stands, its road is still to come (``opening_rows``)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

END, ACT, WAIT, OPEN = ('actions',), ('actions', 'trade_response'), (), ('setup_road',)


@lru_cache(maxsize=1)
def columns():
    """(phase columns by name, pending-offer columns, one slice) of an encoder-v3 row."""
    import encoding_v3 as ev3
    at = ev3.XG0
    return ({p: at + ev3.G_PHASE + i for i, p in enumerate(ev3.PHASES)},
            slice(at + ev3.G_PROPOSER, at + ev3.G_WANT + 5))


def pose(rows, moment):
    """``rows`` [n, 1797 or more] with the phase columns set to ``moment`` and no pending offer (in place)."""
    phase, offer = columns()
    rows[:, list(phase.values())] = 0
    rows[:, offer] = 0
    for p in moment:
        rows[:, phase[p]] = 1
    return rows
