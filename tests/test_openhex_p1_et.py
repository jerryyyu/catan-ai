"""The OpenHex switches composed onto the served P1 (``planner_pv2_tiles_va_p1_oh*``, experiments/openhex-p1-et-dev.json):
pure composition (switches off = P1 action for action; P1's setup settlements kept with E and T on), the same
constants as on T9, the predeclared DEV and its admission sealing the P1 placement net.

Game tests need NumPy and the local T9 and P1 weights (``checkpoints/value_tiles_va_{t9,p1}.npz``, never committed)."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from catan_ai.value_arms_serving import RELEASE_NPZ

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
HAVE_WEIGHTS = all((ROOT / 'checkpoints' / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1'))
needs_model = pytest.mark.skipif(not (HAVE_NUMPY and HAVE_WEIGHTS), reason='needs numpy and the local T9 + P1 weights')
P1 = 'planner_pv2_tiles_va_p1'
DEV = ROOT / 'experiments' / 'openhex-p1-et-dev.json'


def p1(seed):
    from catan_ai.bots import make_policy
    return make_policy(P1, seed)


# ------------------------------------------------------------------------------------------------ pure


# ------------------------------------------------------------------------------------------------ games


@needs_model
def test_arena_admission_seals_each_p1_seats_placement_net(monkeypatch):
    from tools.openhex import arena
    monkeypatch.setenv(arena.STRICT_ENV, '0')   # teardown removes what admit() sets
    monkeypatch.setenv(arena.ECONOMIC_ENV, '')
    monkeypatch.delenv(arena.ECONOMIC_ENV)
    config, _ = arena.load_config(DEV)
    record = arena.admit(dict(config, status='ready'))
    assert record['artifacts'] == {}
    for spec in ('ours:planner_pv2_tiles_va_p1_oh_et', f'ours:{P1}'):
        seat = record['policies'][spec]
        assert seat['value_npz_sha256'] == RELEASE_NPZ['t9'] and seat['setup_npz_sha256'] == RELEASE_NPZ['p1']
        assert seat['model_hash'] == record['economic']['model_hash']
    assert record['policies']['ours:planner_pv2_tiles_va_p1_oh_et']['switches'] == 'ET'
