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


def test_small_logit_difference_still_fails_on_changed_pick():
    view = next(fixture(172))

    class NearTie(torch.nn.Module):
        def forward(self, legal_mask, **kwargs):
            logits = torch.zeros_like(legal_mask, dtype=torch.float32)
            logits[1, 1] = 1e-7
            return {'policy': logits}

    result = compare([view], NearTie().eval(), lambda *_: graph_features_v2(view))
    assert result['output_mismatches']['policy'] == 0
    assert result['flips'] == 1 and not result['passed']


@pytest.mark.parametrize('key', ['graph', 'actions', 'history'])
def test_cache_corruption_fails_before_scoring(monkeypatch, key):
    from scripts import check_joint_graph_parity as check
    unpack = check.unpack

    def corrupt(raw):
        data = unpack(raw)
        data[key].flat[-1] += 1
        return data

    monkeypatch.setattr(check, 'unpack', corrupt)
    with pytest.raises(ValueError, match='cache .* row 1'):
        list(check.cache_pairs(islice(fixture(172), 2)))


@pytest.mark.parametrize('compatible', [True, False])
def test_actual_converter_matches_xor_cache(compatible):
    result = compare(islice(fixture(172), 33), probe_model(), cache_compatible=compatible)
    assert result['passed'] and result['decisions'] == 33
