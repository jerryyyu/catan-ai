from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_dense as d  # noqa: E402
from scripts.joint_cache import pack  # noqa: E402
from scripts.joint_scale_value import END  # noqa: E402
from catan_ai.unified_graph_features import FEATURES  # noqa: E402
from catan_ai.unified_history import HISTORY  # noqa: E402


class Archive(dict):
    read = dict.__getitem__


def game(seed):
    rows = []
    for i, phase in enumerate(('setup_settlement', 'setup_road', 'actions', 'roll', 'actions')):
        graph = np.zeros((d.GLOBAL+1, FEATURES), dtype=np.float32)
        graph[-1, d.PHASES.index(phase)] = 1
        graph[-1, 11] = .5 if i < 2 else 1
        graph[0, 0] = seed * 5 + i
        history = [0] * HISTORY
        if i == 3:
            history[-1] = END
        actions = np.zeros((2, 16), dtype=int)
        actions[:, 5] = int(i == 0)
        y = dict(value=0, policy=1 if i in (0, 4) else -100, belief=[[1]*5]*3)
        if i == 1:
            y = dict(placement_value=2)
        rows.append((dict(graph=graph, history=history, actions=actions), y))
    return pack(rows)


def test_exact_once_across_partial_batches_and_blocks(monkeypatch):
    monkeypatch.setitem(d.CONFIG, 'batch', 4)
    monkeypatch.setitem(d.CONFIG, 'games_per_block', 2)
    entries = [('t13-0', i) for i in range(5)]
    archives = {'t13-0': Archive({str(i): game(i) for i in range(5)})}
    stats = defaultdict(Counter)
    batches = list(d.stream(entries, archives, stats))
    assert list(map(len, batches)) == [4]*6 + [1]
    ids = []
    for batch in batches:
        for (graph, _, menu, y, _), _ in batch:
            i = int(graph[0, 0])
            ids.append(i)
            assert graph[-1, 11] == (.5 if i % 5 < 2 else 0)
            assert len(menu) == (0 if y[0] < 0 else 2)
    assert sorted(ids) == list(range(25)) and ids != sorted(ids)
    assert stats['t13'] == Counter(rows=25, games=5, value=20, placement_value=5, policy=10, belief_cards=300)


def test_dev_masked_handoff_and_gradients():
    entries = [('t13-0', 19)]
    archives = {'t13-0': Archive({'19': game(0)})}
    model = d.JointModel(d.board_layout(), width=64)
    panel = d.evaluate(model, entries, archives, 'cpu')['all']
    assert panel['end_brier'][1] == panel['route_placement'][1] == panel['placement_value'][1] == 1
    assert panel['value'][1] == 4 and panel['belief'][1] == 60
    batch = next(d.stream(entries, archives, defaultdict(Counter)))
    x, y = d.tensors([row for row, _ in batch], 'cpu')
    losses = d.joint_losses(model(*x), y)
    sum(losses.values()).backward()
    for layer in (model.value, model.placement_value, model.policy[-1], model.belief[-1]):
        assert layer.weight.grad is not None and layer.weight.grad.isfinite().all()


def test_gate_checks_counts_and_regressions():
    baseline = {'all': {k: [1., 100] for k in ('end_brier', 'end_nll', 'route_placement',
                                               'placement_value', 'belief', 'policy')}}
    after = {'all': dict(baseline['all'], end_brier=[.99, 100])}
    assert d.compare(baseline, after)['passed']
    after['all']['belief'] = [1.02, 100]
    assert d.compare(baseline, after)['failed'] == ['belief']
    after['all']['belief'][1] -= 1
    with pytest.raises(ValueError, match='unmatched'):
        d.compare(baseline, after)


def test_game_totals_cross_batches_and_paired_bootstrap(monkeypatch):
    monkeypatch.setitem(d.CONFIG, 'batch', 3)
    monkeypatch.setitem(d.CONFIG, 'games_per_block', 1)
    entries = [('t13-0', 19), ('t13-0', 39)]
    archives = {'t13-0': Archive({'19': game(0), '39': game(1)})}
    model = d.JointModel(d.board_layout(), width=64)
    games = {}
    all_rows = d.evaluate(model, entries, archives, 'cpu', games=games)['all']
    assert set(games) == {19, 39} and [r[0] for r in games.values()] == [1, 1]
    for j, key in enumerate(('end_brier', 'end_nll'), 1):
        assert sum(r[j] for r in games.values()) == pytest.approx(all_rows[key][0]*2)
    rows, ci = d.paired(games, games)
    assert ci == [0., 0.] and rows[19] == games[19]+games[19][1:]
    with pytest.raises(ValueError):
        d.paired(games, {19: [3, 1, 0], 39: games[39]})
    orig = next(d.stream(entries, archives, defaultdict(Counter), dev=True, canonical=False))
    assert orig[2][0][0][-1, 11] == 1
    x, y, idx = d.selected_batch([r for r, _ in orig], 'cpu')
    d.parity(model.train(), x, y, idx)
    assert all(p.grad is None for p in model.parameters())


def test_paired_interval_uses_relative_brier_gain():
    before = {1: [2, .3, 1.], 2: [4, .8, 2.]}
    after = {1: [2, .27, 1.], 2: [4, .72, 2.]}
    _, ci = d.paired(before, after)
    assert ci == pytest.approx([.1, .1])
    with pytest.raises(ValueError, match='undefined relative'):
        d.paired({1: [2, 0., 1.]}, {1: after[1]})
