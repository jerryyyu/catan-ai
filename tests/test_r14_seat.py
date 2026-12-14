"""Release 14 candidate seat: Release 13 + D1+D2 dev-card play behind the counted OpenHex bridge (opt-in).

Equivalences (full arena games, every submitted action compared):
* the R14 seat with counting off plays exactly as the ``ours:planner_hybrid_158k_d12`` arena seat;
* the R14 seat with D12 swapped for Release 13 plays exactly as the #336 counted Release 13 seat.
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
R14 = 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158'
R13_COUNTED = 'plugin:tools.openhex.decide_counted:make_seat:checkpoints/u158'
GAMES = [(172, 0), (306, 2)]
FIELD = ['native:random', 'native:random', 'native:random']


def test_r14_seat_runs_d12_on_the_release13_stem():
    from catan_ai import bots, hybrid_serving as hs
    assert dc.R14_POLICY == 'planner_hybrid_158k_d12' and bots.DEVCARD[dc.R14_POLICY] == 'D1+D2'
    assert dc.R14_STEM == f'checkpoints/{hs.RELEASES[hs.PRIMARY][0]}' == 'checkpoints/u158'
    assert dc.seat_policy('make_r14_seat', dc.R14_STEM) == dc.R14_POLICY
    assert dc.seat_policy('make_seat', dc.R14_STEM) == hs.PRIMARY
    assert dc.seat_policy('make_r14_seat', 'checkpoints/value_tiles_va_t9') is None
    with pytest.raises(ValueError):
        dc.make_r14_seat(client=None, color='red', seed=0, arg='checkpoints/value_tiles_va_t9')


def test_tiles_qualification_covers_counted_seats():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import openhex_arena
    config = {'matchups': [{'candidate': R14, 'opponents': ['ours:planner_hybrid_158k',
                                                           'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch',
                                                           R13_COUNTED]}]}
    assert openhex_arena._ours_policies(config) == ['planner_hybrid_158k', 'planner_hybrid_158k_d12']
    bad = {'matchups': [{'candidate': 'plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/x',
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
def test_r14_counting_off_equals_the_d12_seat(monkeypatch):
    _release13_available()
    want, want_rows, _ = _play(monkeypatch, f'ours:{dc.R14_POLICY}')
    monkeypatch.setattr(dc, 'policy_seat', functools.partial(dc.policy_seat, counting=False))
    got, got_rows, _ = _play(monkeypatch, R14)
    assert got_rows == want_rows
    assert got == want


@needs_openhex
def test_r14_with_release13_equals_the_counted_release13_seat(monkeypatch):
    _release13_available()
    want, want_rows, _ = _play(monkeypatch, R13_COUNTED)
    monkeypatch.setattr(dc, 'R14_POLICY', 'planner_hybrid_158k')
    got, got_rows, _ = _play(monkeypatch, R14)
    assert got_rows == want_rows
    assert got == want


@needs_openhex
def test_r14_seat_counts_strictly_on_full_games(monkeypatch):
    _release13_available()
    _, _, rows = _play(monkeypatch, R14)
    for row in rows:
        counted = row['diagnostics'][row['candidate_position']]
        assert counted and all('events' in d['card_counting'] for d in counted)
        assert row['reply_fallbacks'][row['candidate_position']] == 0
