"""scripts/reencode_v2.py replay check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
def test_leaf_tolerance_keeps_every_non_leaf_feature_exact():
    """2026-12-10: replaying an older root on a later source tolerates bit-level leaf-value differences only."""
    import reencode_v2 as r
    stored = [1.0, 0.25, 0.5, 0.3141592653589793, 0.27]
    leafy = stored[:-2] + [stored[-2] + 4e-17, stored[-1] - 1e-16]
    assert r.legacy_matches(stored, stored) and not r.legacy_matches(leafy, stored)  # exact by default
    assert r.legacy_matches(leafy, stored, 1e-12)
    assert not r.legacy_matches(stored[:-2] + [stored[-2] + 1e-9, stored[-1]], stored, 1e-12)
    feature_moved = [1.0, 0.25, 0.5000000000000001] + stored[-2:]
    assert not r.legacy_matches(feature_moved, stored, 1e-12)  # a board/hand feature must match exactly
    assert not r.legacy_matches(stored[:-1], stored, 1e-12)
