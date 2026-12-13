from itertools import islice
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts.check_joint_graph_parity import compare, fixture, graph_features_v2, probe_model  # noqa: E402


def test_graph_comparison_covers_tail_and_all_columns():
    views = list(islice(fixture(172), 33))
    model = probe_model()

    def converter(drift):
        iterator = iter(views)

        def run(raw, board):
            view = next(iterator)
            feats = graph_features_v2(view)
            if drift and view is views[-1]:
                feats['global'][38 + view.seat] = 0
                feats['player'][1, 10] = 1
            return feats
        return run

    same = compare(views, model, converter(False))
    assert same['passed'] and same['decisions'] == 33
    changed = compare(views, model, converter(True))
    assert not changed['passed'] and changed['feature_mismatches'] == 1
    assert changed['columns'] == {'player.10': 1, f'global.{38 + views[-1].seat}': 1}
    assert changed['output_mismatches']['value'] == 1
    with pytest.raises(ValueError, match='no non-forced'):
        compare([], model)
