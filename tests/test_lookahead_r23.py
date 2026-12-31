"""Look-ahead on Release 23 (scripts/lookahead.py, scripts/two_nets.py): off it is Release 23, the turn net never judges a
playout, every changed plan is the plan that is played, and an offer nobody took does not reopen the choice before it."""
import os
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
from scripts import lookahead as la

NATIVE = os.environ.get('CATAN_ENGINE') == 'cython' and os.environ.get('CATAN_TILES_ACCEL') == '1'    # as the screen runs


def test_a_failed_playout_stops_the_arena_and_costs_the_daemon_one_look(capsys):
    """In the arena a fault must show. In a live game Release 23's plan is played and the position is logged."""
    class Seat(la.LookMixin):
        look_stats = {'failed': 0}

        def _looked(self, view, seat, pick, scored):
            raise self.error
    seat, view = Seat(), type('View', (), {'turn': 31})()
    seat.error = la.PlayoutError('too many steps: seed 77, turn 33, hands [1 0 2 0 0]')
    with pytest.raises(la.PlayoutError, match='seed 77'):
        seat._look(view, 2, ['plan'], [])
    seat.look_live = True
    assert seat._look(view, 2, ['plan'], []) == ['plan'] and seat.look_stats['failed'] == 1
    logged = capsys.readouterr().err
    assert logged.count('\n') == 1 and 'LOOK-AHEAD FAILED at turn 31, seat 2' in logged and 'hands [1 0 2 0 0]' in logged
    seat.error = RuntimeError('look-ahead was asked while another net than the plan net is in place')
    with pytest.raises(RuntimeError, match='another net'):  # anything else still stops, live as well
        seat._look(view, 2, ['plan'], [])
