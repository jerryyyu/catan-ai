"""P1+E+T on the selected T12 DEV net (``planner_pv2_tiles_p1et_t12dev``, experiments/openhex-p1et-t12-dev.json).

Pure tests: the predeclared declaration, the fail-closed ``selected_arm`` admission, the pin checks and the served
API. Game tests need NumPy and the local T9 + P1 weights; the real admission test also needs the local T12 DEV
exports (``checkpoints/value_tiles_dev_<arm>.{npz,meta.json}``). Weights are never committed."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False
DEV = ROOT / 'experiments' / 'openhex-p1et-t12-dev.json'


def _copy(tmp_path, **changes):
    data = json.loads(DEV.read_text())
    data.update(changes)
    path = tmp_path / 'dev.json'
    path.write_text(json.dumps(data))
    return path


# ------------------------------------------------------------------------------------------------ declaration


def test_launch_refuses_a_predeclared_copy_before_any_game(tmp_path):
    from scripts import openhex_arena as cli
    copy = _copy(tmp_path, status='predeclared', selected_arm='t12s')
    assert cli.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()
