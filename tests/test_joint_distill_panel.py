from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_distill_panel as panel  # noqa: E402


def test_late_actor_only():
    a = np.zeros((2, 4, 18))
    a[:, 0, 6] = [0.6, 0.7]
    a[:, 0, 17] = [0.2, 0.4]
    assert list(panel.points(a, [6, 7])) == [7, 9]
    with pytest.raises(ValueError):
        panel.points(a, [7, 9])
    a[1, 2, 17] = 0.2
    with pytest.raises(ValueError):
        panel.points(a, [6, 7])


def test_split_disjoint():
    entries = [(f"greedy-{i % 4}", i) for i in range(401)]
    hashes = {n: n for n, _ in entries}
    base = dict(inputs=hashes, games={str(s): [] for _, s in entries})
    meta = dict(roles=dict(dev=entries), inputs=hashes)
    fit = dict(
        train=[("greedy-31", 1000 + i) for i in range(10000)], dev=[("greedy-41", 12000 + i) for i in range(1008)]
    )
    assert panel.split(meta, fit, base) == sorted(entries)
    for k in fit:
        with pytest.raises(ValueError):
            panel.split(meta, dict(fit, **{k: [("other", 400)] + fit[k][1:]}), base)


def test_restores_only_head(tmp_path):
    model = torch.nn.Module()
    model.value = torch.nn.Linear(2, 4)
    model.trunk = torch.nn.Linear(2, 2)
    f = tmp_path / "head.pt"
    state = {k: v.clone() for k, v in model.state_dict().items()}
    state["value.bias"] += 1
    torch.save(dict(state_dict=state), f)
    pin = panel.ref.sha256(f)
    head = panel.restore(model, f, pin)
    assert torch.equal(head.bias, model.value.bias + 1)
    state["trunk.bias"] += 1
    torch.save(dict(state_dict=state), f)
    with pytest.raises(ValueError, match="changed distilled"):
        panel.restore(model, f, pin)
    with pytest.raises(ValueError, match="only value"):
        panel.restore(model, f, panel.ref.sha256(f))


def test_padding_keeps_last_turn_and_all_heads():
    class Encoder:
        def encode(self, g, h):
            assert len(g) == len(h) == 128
            return g[:, :, :4]

    g = np.zeros((129, panel.ref.GLOBAL + 1, 18), dtype=np.float32)
    g[-1, panel.ref.GLOBAL, 0] = 2
    data = dict(graph=g, history=np.zeros((129, 2)))
    rows = [dict(index=i, points=0) for i in range(129)]
    scores = panel.score(Encoder(), dict(parent=lambda x: x, mixed=lambda x: -x), data, rows)
    assert len(scores) == 129 and scores[127]["parent"] == 0.25
    assert scores[-1]["mixed"] < 0.25 < scores[-1]["parent"]
