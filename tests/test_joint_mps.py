from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.joint_mps import CFG, JointModel, board_layout, parity, summary  # noqa: E402
from catan_ai.unified_graph_features import FEATURES, GLOBAL  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


def test_paired_speed_direction_and_counts():
    def block(dense):
        return dict(dense=dict(rows=256, seconds=dense), selected=dict(rows=256, seconds=1))
    rows = [block(2) for _ in range(CFG['pairs'])]
    assert summary(rows)['passed']
    assert summary(rows)['dense_selected_rows_s'] == [128, 256]
    assert not summary([block(1)]*CFG['pairs'])['passed']
    rows[0]['dense']['rows'] -= 1
    with pytest.raises(ValueError, match='unpaired'):
        summary(rows)


def test_weighted_train_parity_on_cpu():
    torch.manual_seed(172228)
    model = JointModel(board_layout(), width=16)
    rows = []
    for n in (0, 2, 4):
        actions = np.zeros((n, 16), dtype=int)
        actions[:, 0] = np.arange(n)
        rows.append((np.zeros((GLOBAL+1, FEATURES), np.float32), np.zeros(HISTORY, int), actions,
                     np.array([0 if n else -100, 0, -100 if n else 1]), np.ones((3, 5), int)))
    weights = dict(policy=1., value=1., placement_value=.5, belief=.2)
    assert max(parity(model, rows, weights, 'cpu')) <= 1e-4
