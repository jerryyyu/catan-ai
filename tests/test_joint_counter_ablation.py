from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')
from scripts import joint_counter_ablation as c  # noqa: E402


def test_disjoint_fixed_sample():
    roles = {role: [(name, 1000*i+j) for i, name in enumerate(c.NAMES) for j in block]
             for role, block in [('train', range(520)), ('dev', range(520, 630))]}
    selected = c.sample(roles)
    assert c.sample(roles) == selected
    assert [len(selected[k]) for k in ('train', 'dev')] == [4096, 800]
    roles['dev'].append(roles['train'][0])
    with pytest.raises(ValueError, match='repeated'):
        c.sample(roles)


@pytest.mark.parametrize('native,train', [(True, True), (False, True), (True, False), (False, False)])
def test_only_counter_changes(native, train):
    class Model:
        calls = 0

        def encode(self, g, h):
            self.calls += 1
            assert len(g) == len(h) == 128
            assert torch.equal(g[:, -1, 0], h[:, 0])
            return g

    model = Model()
    graph = torch.randn(129, c.ref.GLOBAL+1, 12)
    graph[:, -1, 11] = float(native)
    h = graph[:, -1, :1].clone()
    original = graph.clone()
    old, zero = c.features(model, graph, h, native=native, train=train)
    assert torch.equal(original, graph)
    assert torch.equal(old, original[:, -1] if train else zero)
    original[:, -1, 11] = 0.
    assert torch.equal(zero, original[:, -1])
    assert model.calls == (4 if native and train else 2)
    with pytest.raises(ValueError):
        c.features(model, graph, h, native=not native, train=train)


def test_gate_requires_both_sources_and_overall_nll():
    names = ['greedy-17']*100 + ['t13-18']*100
    a = np.tile([10., 1.5, 12.], (200, 1))
    b = a.copy()
    b[:, 1] -= .05
    assert c.compare(a, a, b, names)['advance']
    b[:, 2] += .01
    assert not c.compare(a, a, b, names)['advance']
    b[:, 2] = 12.
    b[:100, 1] = 1.501
    assert not c.compare(a, a, b, names)['advance']
    b[0, 0] += 1
    with pytest.raises(ValueError):
        c.compare(a, a, b, names)
