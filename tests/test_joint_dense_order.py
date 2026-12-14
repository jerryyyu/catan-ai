from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_dense_order as order  # noqa: E402
from test_joint_dense import Archive, game  # noqa: E402

d = order.d


def packed(row):
    return tuple((x.shape, x.dtype.str, x.tobytes()) for x in row)


@pytest.mark.parametrize('steps', [1, 4, 7, 12, 13])
def test_same_prefix_and_reproducible_shuffle(steps, monkeypatch):
    monkeypatch.setitem(d.CONFIG, 'batch', 4)
    monkeypatch.setitem(d.CONFIG, 'games_per_block', 2)
    entries = [('t13-0', i) for i in range(11)]
    archives = {'t13-0': Archive({str(i): game(i) for _, i in entries})}
    original = d.stream(entries, archives, defaultdict(Counter))
    expected = [packed(row) for batch in islice(original, steps) for row, _ in batch]

    def collect(arm):
        audit = {}
        result = list(order.batches(entries, archives, arm, audit, steps=steps, window=4))
        assert [len(b) for b in result] == [4]*steps
        assert audit['rows'] == steps*4
        return [packed(row) for batch in result for row in batch], audit

    control, a = collect('control')
    assert control == expected
    assert collect('slow_input') == (control, a)
    assert collect('slow_encoder') == (control, a)
    assert collect('light') == (control, a)
    assert collect('placement') == (control, a)
    for arm in order.AUX:
        assert collect(arm) == (control, a)
    mixed, b = collect('shuffle')
    assert collect('shuffle') == (mixed, b)
    # Same prefix and the same window-4096 order as #398's shuffle arm.
    assert collect(order.POLICY_ONLY) == (mixed, b)
    assert Counter(mixed) == Counter(control)
    assert a['order_sha256'] == a['prefix_sha256'] == b['prefix_sha256']
    if steps > 1:
        assert a['order_sha256'] != b['order_sha256']
    with pytest.raises(ValueError, match='not enough'):
        list(order.batches(entries, archives, 'control', {}, steps=14, window=4))


def test_lossless_nodes_and_masked_menus():
    data = d.unpack(game(4))
    data['graph'][1:, 5, 3] = -0.
    data['graph'][2:4, 1, 0] = 7
    # Include simultaneous updates and a reversion to a previous value.
    data['graph'][2, 3, 1] = 1.
    rows = [packed(r) for r, _ in d.positions(data.copy(), Counter(), False)]
    compact = order.Game(data)
    assert [packed(compact.row(i)) for i in range(len(rows))] == rows
    assert compact.nodes.nbytes + compact.index.nbytes < sum(len(row[0][2]) for row in rows)


def test_weight_isolation():
    base = d.CONFIG['weights'].copy()
    assert order.weights('control') == order.weights('shuffle') == base
    assert order.weights('light') == dict(base, value=.1, placement_value=.05)
    assert order.weights('placement') == dict(base, placement_value=.05)
    assert order.weights(order.POLICY_ONLY) == dict(base, value=0., placement_value=0., belief=0.)
    assert d.CONFIG['weights'] == base
    with pytest.raises(ValueError):
        order.weights('other')


@pytest.mark.parametrize('arm,disabled', [
    ('aux_control', set()), ('no_placement', {'placement_value'}),
    ('no_belief', {'belief'}), ('no_aux', {'placement_value', 'belief'}),
    ('policy_only_shuffle', {'value', 'placement_value', 'belief'}),
])
def test_frozen_heads_do_not_decay(arm, disabled):
    import torch
    w = order.weights(arm)
    assert w == dict(d.CONFIG['weights'], **dict.fromkeys(disabled, 0.))
    m = d.JointModel(d.board_layout(), width=64)
    order.freeze_disabled(m, w)
    rows = [r for r, _ in d.positions(d.unpack(game(1)), Counter(), False)]
    x, y, idx = d.selected_batch(rows, 'cpu')
    order.weighted_parity(m, x, y, idx, w)
    opt = torch.optim.AdamW(m.parameters(), lr=.1, weight_decay=.1)
    before = {k: v.detach().clone() for k, v in m.named_parameters()}
    order.weighted_loss(d.forward(m, *x, idx), y, w).backward()
    for k, v in m.named_parameters():
        if k.split('.')[0] in ('placement_value', 'belief', 'policy', 'value'):
            assert (v.grad is None) == (k.split('.')[0] in disabled)
    assert m.project.weight.grad is not None
    opt.step()
    for k, v in m.named_parameters():
        if k.split('.')[0] in disabled:
            assert torch.equal(v, before[k])
    # Bitwise unchanged across further AdamW steps with momentum and decay.
    for _ in range(3):
        opt.zero_grad()
        order.weighted_loss(d.forward(m, *x, idx), y, w).backward()
        opt.step()
    for k, v in m.named_parameters():
        if k.split('.')[0] in disabled:
            assert torch.equal(v, before[k])
    if disabled:
        assert not torch.equal(m.policy[0].weight, before['policy.0.weight'])


def test_policy_only_requires_mps():
    with pytest.raises(ValueError, match='matched to the MPS shuffle'):
        order.run(Path('missing'), Path('missing'), order.POLICY_ONLY, 'cpu')


def test_handoff_retains_masked_turns_and_only_changes_value(monkeypatch):
    monkeypatch.setitem(d.CONFIG, 'batch', 4)
    monkeypatch.setitem(d.CONFIG, 'games_per_block', 2)
    entries = [('t13-0', i) for i in range(6)]
    archives = {'t13-0': Archive({str(i): game(i) for _, i in entries})}
    audit = {}
    baseline = {}
    ref = list(order.batches(entries, archives, 'aux_control', baseline, steps=6))
    batches = list(order.batches(entries, archives, 'handoff', audit, steps=6))
    count = 0
    for batch, control in zip(batches, ref, strict=True):
        for row, expected in zip(batch, control, strict=True):
            if int(expected[0][0, 0]) % 5 == 2:
                count += 1
                assert row[3].tolist() == [-100, 0, -100]
            else:
                expected[3][1] = -100
            assert packed(row) == packed(expected)
    assert audit == dict(baseline, handoffs=count, masked_handoffs=count)
    assert count > 0 and order.weights('handoff') == order.weights('aux_control')


@pytest.mark.parametrize('input_only', [False, True])
def test_slow_group_matches_reference_adamw(input_only):
    import copy
    import torch

    assert order.weights('slow_input' if input_only else 'slow_encoder') == order.weights('aux_control')
    model = d.JointModel(d.board_layout(), width=64)
    original = copy.deepcopy(model)
    opt = order.slow_optimizer(model, input_only=input_only)
    expected = dict(original.named_parameters())
    # Determine encoder membership independently from the forward computation.
    graph = torch.zeros(1, d.GLOBAL+1, model.project.in_features)
    history = torch.zeros(1, len(model.history_position), dtype=torch.long)
    original.encode(graph, history).sum().backward()
    shared = {k for k, v in expected.items() if v.grad is not None}
    assert shared and 'node_position' in shared and 'action_kind.weight' not in shared
    if input_only:
        shared = {'project.weight', 'project.bias', 'kind.weight'}
    for group, rate in zip(opt.param_groups, (2e-6, 2e-5), strict=True):
        assert group['lr'] == rate and group['weight_decay'] == .01
        assert {k for k, v in model.named_parameters() if any(v is p for p in group['params'])} == (
            shared if rate == 2e-6 else set(expected)-shared)
    # Use independent optimizers as a reference including momentum and decay.
    refs = [torch.optim.AdamW([v for k, v in expected.items() if (k in shared) == encoder],
                              lr=rate, weight_decay=.01) for encoder, rate in [(True, 2e-6), (False, 2e-5)]]
    for g in (1., -.25):
        for m in (model, original):
            for v in m.parameters():
                v.grad = torch.full_like(v, g)
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        opt.step()
        for ref in refs:
            ref.step()
        for k, v in model.named_parameters():
            assert torch.equal(v, expected[k])
    model.unclassified = torch.nn.Linear(1, 1)
    with pytest.raises(ValueError):
        order.slow_optimizer(model, input_only=input_only)
