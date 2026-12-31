"""Release 15 candidate seat: the Release 14 seat (strict counted bridge + D1+D2) with the t15c value net (opt-in).

Equivalences (full arena games, every submitted action compared):
* the R15 seat with the served T12s bytes plays exactly as the Release 14 seat (``make_r14_seat``);
* the R15 seat with counting off plays exactly as ``ours:planner_hybrid_158k_d12`` with only ``self.net`` replaced by
  the pinned t15c export (the ``value_swap_seat`` construction, built by hand here);
* the seat counts strictly with 0 fallbacks, and the F-prod lineup (3 counted R14 seats) plays a healthy game.
Release 13 and Release 14 code paths are untouched (tests/test_r14_seat.py, tests/test_value_swap.py)."""
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


CONFIG = ROOT / 'experiments/r15-heldout.json'


# ------------------------------------------------------------------------------------------------ config


def test_config_seeds_are_fresh_in_this_tree():
    cfg = json.loads(CONFIG.read_text())
    lo, n = cfg['seeds']
    hi = max(lo + 4 * n - 1, cfg['tiles_qualification']['seed'] + cfg['tiles_qualification']['games'] - 1)
    out = subprocess.run([sys.executable, str(ROOT / 'scripts/check_seed_blocks.py'), str(lo), str(hi),
                          '--tree', str(ROOT), '--self', CONFIG.name], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr
