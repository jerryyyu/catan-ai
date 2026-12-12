import random

import pytest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_cache import pack, unpack  # noqa: E402
from scripts.joint_fit import select, tensors  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_model import collate_joint  # noqa: E402


def test_packed_batch_matches_native_masks_and_targets():
    game = Game.new(list('abcd'), 172)
    obs = Observation.from_game(game, game.current)
    rows = [(joint_inputs(obs), dict(value=2, policy=3, belief=[[0, 1, 2, 3, 4]]*3)),
            (joint_inputs(obs, candidates=[]), dict(placement_value=1))]
    data = unpack(pack(rows))
    cfg = dict(uniform_value_rows=0, samples_per_route=[0, 1, 0, 0, 0], placement_afterstates=1)
    assert select(data, cfg, random.Random(172)) == [0, 1]
    flat = [(data['graph'][i], data['history'][i], data['actions'][slice(*data['offsets'][i:i+2])],
             data['labels'][i], data['belief'][i]) for i in range(2)]
    x, y = tensors(flat, 'cpu')
    raw, labels = collate_joint(rows)
    for name, tensor in zip(('graph', 'history', 'actions', 'legal_mask'), x, strict=True):
        assert torch.equal(raw[name], tensor)
    for k in y:
        assert torch.equal(y[k], labels[k])


def test_seal_and_game_split(tmp_path):
    from contextlib import ExitStack
    import json
    from zipfile import ZipFile
    from scripts.joint_fit import inventory, sha256

    folder = tmp_path / 't13-0'
    folder.mkdir()
    path = folder / 'games.zip'
    with ZipFile(path, 'w') as archive:
        for seed in (18, 19):
            archive.writestr(str(seed), 'data')
    cfg = dict(inputs=['t13-0'], dev_modulus=20, dev_residue=19, cache_revision='head',
               source_sha256={'t13-0': 'input'})
    data = dict(schema='joint-cache-v1', split='train', source='t13', index=0, backend='cython',
                outcomes=[dict(seed=18), dict(seed=19)], archive_sha256=sha256(path),
                revision=dict(head='head', dirty=False), input_sha256='input')
    seal = folder / 'DONE.json'
    seal.write_text(json.dumps(data))
    with ExitStack() as stack:
        _, _, roles = inventory(tmp_path, cfg, stack)
        assert roles == dict(train=[('t13-0', 18)], dev=[('t13-0', 19)])
        for change in [dict(split='test'), dict(input_sha256='changed'), dict(outcomes=[])]:
            seal.write_text(json.dumps(dict(data, **change)))
            with pytest.raises(ValueError):
                inventory(tmp_path, cfg, stack)
        seal.write_text(json.dumps(data))
        path.write_bytes(b'changed')
        with pytest.raises(ValueError):
            inventory(tmp_path, cfg, stack)


def test_greedy_weight_masks_invalid_rows_and_scales_gradient():
    from scripts.joint_fit import weighted_policy
    scores = torch.zeros((3, 2), requires_grad=True)
    targets = torch.tensor([0, 0, -100])
    weights = torch.tensor([1., 4., 4.])
    loss = weighted_policy(scores, targets, weights)
    loss.backward()
    assert torch.equal(scores.grad[0] * 4, scores.grad[1])
    assert scores.grad[2].abs().sum() == 0
    assert weighted_policy(scores, torch.full_like(targets, -100), weights).item() == 0


def test_weight_gate_checks_both_sources_and_rejects_unpaired_labels():
    from scripts.joint_fit import comparison
    cfg = dict(minimum_relative_nll_gain=.05)
    arm = dict(minimum_greedy_reduction=.02, maximum_t13_regression=.05)

    def result(greedy, t13):
        metrics = {k: dict(n=2, masked=1, uniform=2., nll=v, relative_gain=1-v/2.)
                   for k, v in [('greedy', greedy), ('t13', t13)]}
        return [dict(metrics=metrics, train_rows=4)]

    control = dict(epochs=result(1., 1.))
    assert comparison(control, result(.97, 1.04), arm, cfg)['passed']
    assert not comparison(control, result(.97, 1.06), arm, cfg)['passed']
    assert not comparison(control, result(.99, .99), arm, cfg)['passed']
    changed = result(.97, 1.)
    changed[0]['metrics']['greedy']['n'] += 1
    with pytest.raises(ValueError, match='unpaired evaluation'):
        comparison(control, changed, arm, cfg)


def test_proposal_mass_independent_of_bundle_count_and_masked_gradients():
    from scripts.joint_proposal import factor
    kinds = torch.tensor([[False, True, True, True]] * 4)
    mask = torch.tensor([[1,1,0,0], [1,1,1,1], [1,0,0,0], [0,0,0,0]], dtype=torch.bool)
    gate = torch.zeros(4, requires_grad=True)
    scores = torch.randn(4, 4, requires_grad=True)
    result = factor(scores, mask, kinds, gate)
    assert torch.isfinite(result).all()
    assert torch.allclose(result[:2].softmax(1)[:, 0], torch.full((2,), .5))
    assert result[2, 0] == scores[2, 0]
    torch.nn.functional.cross_entropy(result, torch.tensor([0,1,0,-100])).backward()
    assert torch.allclose(gate.grad, torch.tensor([1/6, -1/6, 0., 0.]))
    assert torch.isfinite(scores.grad).all() and not scores.grad[~mask].any()


def test_proposal_metrics_count_false_offers_only_on_eligible_rows():
    from scripts.joint_proposal import OFFER, proposal_counts, rates
    kinds = torch.tensor([[0, OFFER, OFFER]]*5)
    legal = torch.ones_like(kinds, dtype=torch.bool)
    legal[3, 1:] = False
    logits = torch.tensor([[0., 1., 2.], [0., 1., 2.], [4., 1., 2.], [0., 1., 2.], [1., 0., 0.]])
    report = rates(proposal_counts(logits, kinds, legal, torch.tensor([2,0,1,0,-100])))
    assert report['counts']['n'] == 3
    assert report['recall'] == report['bundle_accuracy'] == report['exact_offer'] == .5
    assert report['false_positive_rate'] == 1


def test_gate_requires_both_recall_and_false_offer_control():
    from scripts.joint_proposal import compare_gate
    arm = dict(minimum_gate_reduction=.02, minimum_recall=.15, maximum_false_positive_rate=.1,
               minimum_bundle_accuracy=.05)
    baseline = dict(counts=dict(n=100, positives=20), binary_nll=.5)
    variant = dict(baseline, binary_nll=.48, recall=.15, false_positive_rate=.1, bundle_accuracy=.05)
    assert compare_gate(baseline, variant, arm)
    for change in [dict(recall=0), dict(false_positive_rate=.11), dict(binary_nll=.5), dict(bundle_accuracy=.04)]:
        assert not compare_gate(baseline, dict(variant, **change), arm)
    with pytest.raises(ValueError):
        compare_gate(baseline, dict(variant, counts=dict(n=99, positives=20)), arm)
