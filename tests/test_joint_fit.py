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


@pytest.mark.parametrize('sample', [0, 1, 6, 16])
def test_sparse_sample_exact_with_repeated_changes_and_empty_rows(sample):
    import numpy as np
    from scripts.joint_fit import sample_game

    game = Game.new(list('abcd'), 172)
    rows = []
    for i in range(16):
        obs = Observation.from_game(game, game.current)
        x = joint_inputs(obs)
        x['graph'][0][0] = (-1.0 if i % 2 else 1.0) * (i % 3)
        rows.append((x, dict(value=i % 4, policy=0)))
        game.apply(game.current, obs.actions[0])
    raw = pack(rows)
    full = unpack(raw)
    cfg = dict(uniform_value_rows=sample, samples_per_route=[0]*5, placement_afterstates=0)
    a, b = random.Random(172), random.Random(172)
    data, indices, graphs = sample_game(raw, cfg, a)
    assert indices == select(full, cfg, b) and a.getstate() == b.getstate()
    assert graphs.shape == full['graph'][indices].shape
    assert graphs.tobytes() == full['graph'][indices].tobytes()
    for key in ('history', 'belief', 'actions', 'offsets', 'labels'):
        assert np.array_equal(data[key], full[key])


def test_scale_admission_checks_source_and_seed_list(tmp_path):
    from contextlib import ExitStack
    from zipfile import ZipFile
    import hashlib
    import json

    from scripts.joint_fit import inventory, sha256

    name = 'milestone-1'
    folder = tmp_path / name
    folder.mkdir()
    path = folder / 'games.zip'
    cfg = dict(inputs=[name], dev_modulus=20, dev_residue=19,
               cache_revisions={'milestone': 'correct', 'greedy': 'different'},
               seed_sha256={name: hashlib.sha256(b'[18,19]').hexdigest()},
               source_sha256={name: 'receipt'})
    for head, seeds in [('correct', [18, 19]), ('different', [18, 19]),
                        ('correct', [18]), ('correct', [18, 20])]:
        with ZipFile(path, 'w') as archive:
            for seed in seeds:
                archive.writestr(str(seed), 'data')
        data = dict(schema='joint-cache-v1', split='train', source='milestone', index=1, backend='cython',
                    outcomes=[dict(seed=seed) for seed in seeds], archive_sha256=sha256(path),
                    revision=dict(head=head, dirty=False), input_sha256='receipt')
        (folder / 'DONE.json').write_text(json.dumps(data))
        with ExitStack() as stack:
            if head == 'correct' and seeds == [18, 19]:
                assert inventory(tmp_path, cfg, stack)[2]['dev'] == [(name, 19)]
            else:
                with pytest.raises(ValueError, match='unexpected'):
                    inventory(tmp_path, cfg, stack)


def test_cycle_covers_each_route_before_repeating():
    import numpy as np

    # Eight normal choices, two placements, one masked placement value.
    labels = np.full((11, 3), -100)
    labels[:10, 0] = 0
    labels[-1, 2] = 2
    moves = np.zeros((10, 16), dtype=int)
    moves[-2:, 5] = 1
    data = dict(labels=labels, actions=moves, offsets=np.minimum(np.arange(12), 10))
    cfg = dict(uniform_value_rows=0, samples_per_route=[4, 1, 0, 0, 0], placement_afterstates=1)

    def picks(epoch):
        return set(select(data, cfg, random.Random(91), (random.Random('game'), epoch)))

    assert picks(1) & picks(2) == {10}
    assert picks(1) | picks(2) == set(range(11))
    assert picks(1) == picks(3)


def test_expansion_requires_paired_dev_and_both_greedy_cohorts():
    from scripts.joint_fit import expansion_gate

    old = dict(n=10, masked=1, uniform=2., nll=1.)
    sources = ('t13', 'greedy', 'milestone')
    parent = dict(epochs=[dict(metrics=dict.fromkeys(sources, old))])
    cfg = dict(minimum_greedy_gain=.01, maximum_t13_regression=.02, minimum_relative_nll_gain=.05)
    metrics = {key: dict(old, nll=.97, relative_gain=.5) for key in (*sources, 'public')}
    assert expansion_gate(parent, metrics, cfg)['passed']
    metrics['public']['relative_gain'] = .02
    assert not expansion_gate(parent, metrics, cfg)['passed']
    metrics['public']['relative_gain'] = .5
    metrics['milestone']['nll'] = 1.
    assert not expansion_gate(parent, metrics, cfg)['passed']
    metrics['greedy']['masked'] += 1
    with pytest.raises(ValueError, match='paired'):
        expansion_gate(parent, metrics, cfg)


def test_mixed_producers_require_complete_shard_pins(tmp_path):
    from contextlib import ExitStack
    import hashlib
    import json
    from zipfile import ZipFile
    from scripts.joint_fit import inventory, sha256

    names = ['greedy-0', 'greedy-120']
    cfg = dict(inputs=names, dev_modulus=20, dev_residue=19, seal_sha256={},
               seed_sha256={}, shard_revisions={}, source_sha256={})
    for name, seed, revision in zip(names, [18, 19], ['a'*40, 'b'*40], strict=True):
        folder = tmp_path / name
        folder.mkdir()
        archive = folder / 'games.zip'
        with ZipFile(archive, 'w') as z:
            z.writestr(str(seed), 'data')
        data = dict(schema='joint-cache-v1', split='train', source='greedy', index=int(name.split('-')[1]),
                    backend='cython', outcomes=[dict(seed=seed)], archive_sha256=sha256(archive),
                    revision=dict(head=revision, dirty=False), input_sha256=name)
        seal = folder / 'DONE.json'
        seal.write_text(json.dumps(data))
        cfg['seal_sha256'][name] = sha256(seal)
        cfg['source_sha256'][name] = name
        cfg['shard_revisions'][name] = revision
        cfg['seed_sha256'][name] = hashlib.sha256(json.dumps([seed]).encode()).hexdigest()
    with ExitStack() as stack:
        assert inventory(tmp_path, cfg, stack)[2] == dict(train=[(names[0], 18)], dev=[(names[1], 19)])
        for key in ('seal_sha256', 'source_sha256', 'seed_sha256', 'shard_revisions'):
            for replacement in ({}, dict.fromkeys(names, cfg[key][names[0]])):
                with pytest.raises(ValueError):
                    inventory(tmp_path, {**cfg, key: replacement}, stack)
        with pytest.raises(ValueError):
            inventory(tmp_path, dict(cfg, cache_revisions={'greedy': 'a'*40}), stack)


def test_six_reference_preserves_order_and_weights_by_decisions(tmp_path):
    import json
    from scripts.joint_fit import PANELS, matched_reference, panel_gain, sha256

    recipe = dict(inputs=['old'], epochs=1)
    cfg = dict(reference_revision='a'*40, seal_sha256={'old': 'seal'})
    roles = dict(train=[('old', 1), ('new', 2)], dev=[('old', 19), ('old', 39)])
    metrics = {key: dict(n=1, masked=0, uniform=3., nll=2.) for key in PANELS}
    metrics['t13']['n'] = 7
    weights = tmp_path / 'epoch-1.pt'
    weights.write_bytes(b'weights')
    ref = dict(config=recipe, inputs={'old': 'seal'}, revision=dict(head='a'*40, dirty=False),
               device='mps', parent='parent', roles=dict(train=[('old', 1)], dev=roles['dev']),
               epochs=[dict(epoch=1, sha256=sha256(weights), metrics=metrics)])
    (tmp_path / 'DONE.json').write_text(json.dumps(ref))
    _, base = matched_reference(tmp_path, recipe, cfg, roles, 'parent')
    metrics['t13']['nll'] = 1.
    metrics['t10_new'] = dict(n=100, nll=100.)
    assert panel_gain(base, metrics) == pytest.approx(.25)
    metrics['public']['masked'] += 1
    with pytest.raises(ValueError, match='panel'):
        panel_gain(base, metrics)
    roles['dev'].reverse()
    with pytest.raises(ValueError, match='reference'):
        matched_reference(tmp_path, recipe, cfg, roles, 'parent')
    roles['dev'].reverse()
    weights.write_bytes(b'changed')
    with pytest.raises(ValueError, match='reference'):
        matched_reference(tmp_path, recipe, cfg, roles, 'parent')


def test_six_extends_five_without_changing_sampling_or_shared_data():
    import json
    from scripts.joint_fit import NEW_PANELS

    five, six = [json.loads(Path(f'experiments/joint-172-{name}.json').read_bytes())
                 for name in ('expand', 'six')]
    assert six['inputs'][:len(five['inputs'])] == five['inputs']
    assert {n.split('-')[0] + '_new' for n in set(six['inputs']) - set(five['inputs'])} == NEW_PANELS
    for name in five['inputs']:
        for key in ('seal_sha256', 'seed_sha256', 'source_sha256'):
            assert six[key][name] == five[key][name]
        assert six['shard_revisions'][name] == five['cache_revisions'][name.split('-')[0]]
    for key in five.keys() - {'inputs', 'stage', 'dev_gate', 'seal_sha256', 'seed_sha256',
                              'source_sha256', 'cache_revisions'}:
        assert six[key] == five[key]


def test_shards_under_low_file_limit(tmp_path):
    import json
    import subprocess
    from zipfile import ZIP_DEFLATED, ZipFile
    from scripts.joint_fit import sha256

    for i in range(130):
        folder = tmp_path / f't13-{i}'
        folder.mkdir()
        path = folder / 'games.zip'
        with ZipFile(path, 'w', ZIP_DEFLATED) as archive:
            archive.writestr(str(i), str(i) * 5000)
        data = dict(schema='joint-cache-v1', split='train', source='t13', index=i,
                    backend='cython', outcomes=[dict(seed=i)], archive_sha256=sha256(path),
                    revision=dict(head='head', dirty=False), input_sha256='input')
        (folder / 'DONE.json').write_text(json.dumps(data))

    subprocess.run([sys.executable, '-c', """
from contextlib import ExitStack
from pathlib import Path
import random
import resource
import sys
from scripts.joint_fit import inventory

root = Path(sys.argv[1])
soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
names = [f't13-{i}' for i in range(130)]
cfg = dict(inputs=names, dev_modulus=20, dev_residue=19, cache_revision='head',
           source_sha256=dict.fromkeys(names, 'input'))
with ExitStack() as stack:
    a, _, roles = inventory(root, cfg, stack)
    b, _, _ = inventory(root, cfg, stack)
    rows = roles['train'] + roles['dev']
    random.Random(172).shuffle(rows)
    for name, seed in rows:
        assert a[name].read(str(seed)) == b[name].read(str(seed)) == str(seed).encode() * 5000
    (root / 't13-1/games.zip').replace(root / 't13-0/games.zip')
    try:
        a['t13-0'].read('0')
    except ValueError as exc:
        assert 'cache archive changed' in str(exc)
    else:
        raise AssertionError('replacement accepted')
assert all(z.fp is None for z in a.values())
""", str(tmp_path)], check=True, cwd=Path(__file__).resolve().parents[1])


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
