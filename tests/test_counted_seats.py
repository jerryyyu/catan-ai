"""Our counted arena seats on full OpenHex games: every decision counts cards strictly and none falls back."""
from pathlib import Path

import pytest

pytest.importorskip('numpy')
pytest.importorskip('torch')
import synthetic_nets
from tools.openhex import arena
from tools.openhex.client import REFERENCE

pytestmark = pytest.mark.skipif(not Path(REFERENCE / 'openhex/engine.py').exists(), reason='needs local OpenHex')


@pytest.mark.parametrize(('factory', 'stem'), [('make_r14_seat', 'u158'), ('make_seat', 'value_tiles_va_t9')])
def test_a_counted_seat_counts_every_decision(monkeypatch, factory, stem):
    synthetic_nets.install(monkeypatch)
    spec = f'plugin:tools.openhex.decide_counted:{factory}:checkpoints/{stem}'
    row, _ = arena.play_game(172, 1, [spec, 'native:random', 'native:random', 'native:random'], max_actions=1500)
    assert row['healthy'] and row['crash'] is None, row
    seat = row['candidate_position']
    counted = row['diagnostics'][seat]
    assert counted and all('events' in d['card_counting'] for d in counted)
    assert row['reply_fallbacks'][seat] == 0
