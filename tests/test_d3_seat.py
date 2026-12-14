"""D3 candidate seat: the Release 14 seat with D3 card -> trade -> build plans (tools/openhex/decide_counted.make_d3_seat).

Equivalences (full arena games, every submitted action compared):
* D3 switched off (``bots.DEVCARD_TRADES`` -> 'D1+D2'), the D3 seat plays exactly as the Release 14 seat;
* counting off, the D3 seat plays exactly as the ``ours:planner_hybrid_158k_d123`` arena seat.
"""
import functools
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.openhex import decide_counted as dc  # noqa: E402
from tools.openhex.client import REFERENCE, LocalTable  # noqa: E402

needs_openhex = pytest.mark.skipif(not (REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')
D3 = 'plugin:tools.openhex.decide_counted:make_d3_seat:checkpoints/u158'
R14 = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
GAMES = [(172, 0), (306, 2), (16160004, 2)]
FIELD = ['native:random', 'native:random', 'native:random']


def test_tiles_qualification_covers_the_d3_seat():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_arena
    config = {'matchups': [{'candidate': D3, 'opponents': [R14, 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch',
                                                          R14]}]}
    assert openhex_arena._ours_policies(config) == ['planner_hybrid_158k_d12', 'planner_hybrid_158k_d123']
    bad = {'matchups': [{'candidate': 'plugin:tools.openhex.decide_counted:make_d3_seat:checkpoints/x',
                         'opponents': []}]}
    with pytest.raises(openhex_arena.AdmissionRefused):
        openhex_arena._ours_policies(bad)


def _release13_available():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving as hs
    if not (hs.CHECKPOINTS / 'u158.npz').exists():
        pytest.skip('needs local Release 13 weights')


def _play(monkeypatch, spec):
    """Every submitted (color, action) of the arena games in ``GAMES`` with ``spec`` as candidate."""
    from tools.openhex import arena
    log = []
    submit = LocalTable.submit

    def recording(self, color, action):
        log.append((color, action))
        return submit(self, color, action)
    with monkeypatch.context() as m:
        m.setattr(LocalTable, 'submit', recording)
        rows = [arena.play_game(seed, rotation, [spec, *FIELD], max_actions=1500)[0] for seed, rotation in GAMES]
    for row in rows:
        assert row['healthy'] and row['crash'] is None, row
    return log, [(r['vp'], r['turns'], r['actions'], r['winner_position']) for r in rows], rows


@needs_openhex
def test_d3_off_equals_the_release14_seat(monkeypatch):
    _release13_available()
    from catan_ai import bots
    want, want_rows, _ = _play(monkeypatch, R14)
    monkeypatch.setitem(bots.DEVCARD_TRADES, dc.D3_POLICY, 'D1+D2')
    got, got_rows, _ = _play(monkeypatch, D3)
    assert got_rows == want_rows
    assert got == want


@needs_openhex
def test_d3_counting_off_equals_the_d123_seat(monkeypatch):
    _release13_available()
    want, want_rows, _ = _play(monkeypatch, f'ours:{dc.D3_POLICY}')
    monkeypatch.setattr(dc, 'policy_seat', functools.partial(dc.policy_seat, counting=False))
    got, got_rows, _ = _play(monkeypatch, D3)
    assert got_rows == want_rows
    assert got == want


@needs_openhex
def test_d3_seat_counts_strictly_on_full_games(monkeypatch):
    _release13_available()
    _, _, rows = _play(monkeypatch, D3)
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
