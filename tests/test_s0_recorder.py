"""Distillation S0 recorder: trace identity, join integrity and the private-information boundary."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]



# ------------------------------------------------------------------------------------------------ bulk declaration
BULK = json.loads((ROOT / 'experiments' / 's0-bulk.json').read_text())


def test_bulk_blocks_pass_the_s1_splits_check():
    """#332's exact-count, fixture-disjoint, no-leakage check (skips until it is on the tree)."""
    split = BULK['split']
    fit = pytest.importorskip('scripts.joint_search_twin_fit')
    fit.splits(range(split['train'][0], split['train'][0] + 18432), range(split['dev'][0], split['dev'][0] + 2048))
