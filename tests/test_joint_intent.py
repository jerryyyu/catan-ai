import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")

from scripts.joint_intent import OFFER, GLOBAL, Intent, features, evaluate, fit  # noqa: E402


def test_offer_mass_and_no_padding_or_label_dependency():
    graph = torch.zeros(1, GLOBAL+1, 35)
    tokens = torch.zeros(1, GLOBAL+1, 64)
    actions = torch.zeros(1, 4, 16, dtype=torch.long)
    actions[0, 1:3, 1] = OFFER
    legal = torch.tensor([[True, True, True, False]])
    scores = torch.tensor([[0.4, 0., 0., 999.]])
    x, a, b = features(graph, tokens, actions, legal, scores)
    assert (a.item(), b.item()) == (1, 0)
    assert x[0, 0].item() == pytest.approx(0.293147, abs=1e-6)
    assert x[0, 1].item() == pytest.approx(-0.4)
    actions[0, 3, 1] = OFFER
    assert torch.allclose(
        x, features(graph, tokens, actions, legal, scores+1)[0])
    with pytest.raises(ValueError):
        features(graph, tokens, actions, legal & actions[..., 1].eq(OFFER), scores)


def test_gate_metrics_keep_missed_bundles_and_zero_menu_games():
    cfg = json.loads(Path('experiments/joint-172-intent.json').read_bytes())
    x = torch.tensor([[1.], [1.], [1.], [-1.]])
    truth = torch.tensor([True, True, False, False])
    data = (x, truth, torch.tensor([True, False, False, False]), ~truth,
            torch.zeros_like(truth), torch.tensor([1, 1, 2, 2]))
    gate = Intent(1)
    for p in gate.parameters():
        p.data.zero_()
    m, games = evaluate(data, gate, [('g', k) for k in (1, 2, 3)], cfg)
    assert games[3]['n'] == 0
    assert m['gate'] == m['grouped']
    assert not m['passed']
    assert m['gate']['offer_exact'] == m['bundle_accuracy'] == .5
    assert m['gate']['exact'] == m['gate']['fpr'] == .5
    assert m['flat']['recall'] == 0
    assert m['relative_nll_reduction_ci95'] == [0., 0.]
    assert torch.isfinite(fit(x, truth, cfg)(x)).all()


def test_extraction_ignores_privileged_targets_and_excludes_unlabeled_rows():
    from scripts.joint_cache import pack
    from types import SimpleNamespace
    from scripts.joint_intent import extract
    from scripts.joint_model import JointModel
    from scripts.t13_policy_data import board_layout
    from catan_ai.unified_history import HISTORY

    model = JointModel(board_layout()).eval()
    move = [0]*16
    offer = [GLOBAL, OFFER, 0, 0, 0, 2] + [0]*10
    view = dict(graph=[[0.]*35 for _ in range(GLOBAL+1)], history=[0]*HISTORY, actions=[move, offer])

    def sample(choice):
        y = dict(policy=choice, value=choice, belief=[[choice]*5]*3)
        raw = pack([(view, y), (view, dict(policy=-100)), (dict(view, actions=[move]), dict(policy=0))])
        return extract([('g', 7)], {'g': SimpleNamespace(read={'7': raw}.__getitem__)}, model)

    first, second = sample(0), sample(1)
    assert torch.equal(first[0], second[0])
    assert first[1].tolist() == [False] and second[1].tolist() == [True]
    assert first[-1].tolist() == [7]
