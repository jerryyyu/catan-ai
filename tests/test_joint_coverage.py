from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')

from scripts.joint_cache import pack  # noqa: E402
from scripts.joint_coverage import coverage  # noqa: E402
from scripts.joint_fit import batches  # noqa: E402
from scripts.joint_inputs import HEADS, KINDS  # noqa: E402
from catan_ai.unified_graph_features import GLOBAL, FEATURES  # noqa: E402


def test_exposure_matches_actual_batches_and_excludes_masked_rows():
    actions = [[GLOBAL, KINDS.index(kind), 0, 0, 0, HEADS.index('response')] + [0]*10
               for kind in ['accept_trade', 'reject_trade']]
    inputs = dict(graph=[[0.] * FEATURES] * (GLOBAL + 1), history=[0], actions=actions)
    raw = pack([(inputs, dict(policy=k)) for k in [-100, 0, 1, 1, 1]])
    entries = [('t13-0', i) for i in range(1, 6)]
    archives = {'t13-0': SimpleNamespace(read={str(i): raw for i in range(1, 7)}.__getitem__)}
    cfg = dict(epochs=3, seed=172, batch=4, uniform_value_rows=1,
               samples_per_route=[0, 0, 0, 2, 0], placement_afterstates=0)
    result = coverage(archives, entries, cfg)
    counts = result['policy']['t13']
    assert counts['eligible'] == {'accept_trade': 5, 'reject_trade': 15}
    for epoch in range(1, 4):
        rows = [row for batch in batches(entries, archives, cfg, epoch) for row in batch]
        assert result['sampled_rows_including_masked'][str(epoch)] == len(rows)
        assert counts[f'epoch_{epoch}'] == Counter(
            KINDS[a[y[0], 1]] for _, _, a, y, _ in rows if y[0] >= 0)
    assert counts['epoch_1'] <= counts['unique'] <= counts['eligible']
    cfg.update(uniform_value_rows=5)
    assert coverage(archives, entries, cfg)['policy']['t13']['unique'] == counts['eligible']
