import os
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from scripts import joint_setup_retention as t  # noqa: E402


def test_separate_routes():
    graph = torch.zeros((3, t.d.GLOBAL + 1, 16))
    graph[0, t.d.GLOBAL, t.d.SETUP[0]] = 1
    graph[1:, t.d.GLOBAL, t.d.SETUP[1]] = 1
    actions = torch.zeros((3, 2, 16), dtype=torch.long)
    actions[0, 1, 5] = t.d.HEADS.index("placement")
    labels = torch.tensor([1, 0, 0])
    x = (graph, None, actions)
    assert t.phases(x, labels).tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="masked"):
        t.phases(x, torch.tensor([1, 0, -100]))
    actions[1, 0, 5] = t.d.HEADS.index("placement")
    with pytest.raises(ValueError, match="route"):
        t.phases(x, labels)


def test_pooled_loss_uses_decisions_not_mean_of_phases():
    a = np.array([[[8, 8, 8, 8], [4, 4, 4, 4.24]]] * 5)
    result = t.summarize(a, ["parent", "control", "arm"])
    assert not result["settlement"]["vs_control"]["arm"]["above_one_percent"]
    assert result["road"]["vs_control"]["arm"]["relative"] == pytest.approx(0.06)
    assert result["setup"]["vs_control"]["arm"]["ci95"] == pytest.approx([0.02, 0.02])
    assert result["setup"]["count"] == 60
    a[0, 0, 0] = 0
    with pytest.raises(ValueError):
        t.summarize(a, ["parent", "control", "arm"])


@pytest.mark.skipif("SETUP_FIXTURE" not in os.environ, reason="local #398 control")
def test_pinned_control():
    import io
    import json

    q = t.q
    root = Path(os.environ["SETUP_FIXTURE"])
    parent = root / "order/runs/prefix/fit"
    ref = root / "valpanel/runs/reference"
    runs = root / "order/runs/arms"
    pin = "c0c71fb241ba2c17db9a3c3e998ea53d3f6920da6c70a5e1a50551a907917432"
    base, snapshots = q.inputs(parent, runs, [pin], ("control",))
    models = {}
    for name, raw in snapshots.items():
        m = t.d.JointModel(t.d.board_layout(), width=64)
        m.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state_dict"])
        models[name] = m.eval()
    torch.set_num_threads(1)
    with t.ExitStack() as stack:
        archives, h, roles = t.d.inventory(ref / "input", q.recipe("scale"), stack)
        assert h == json.loads(q.read(ref / "eval1.json", q.CFG["end"]))["inputs"]
        entries = sorted((k, s) for k, s in roles["dev"] if k.startswith("greedy-"))
        assert len(entries) == 401 and set(entries) <= set(map(tuple, base["roles"]["dev"]))
        a, audit = t.score(entries, archives, models)
        for row in audit.values():
            assert row["choices"] == 6416 and row["legal_logits"] >= 6416
        print(audit)
        assert a.shape == (401, 2, 3)
        summary = t.summarize(a, list(models))
        for phase, parent_loss, control_loss in [
            ("settlement", 0.40622473, 0.46918385),
            ("road", 0.50316815, 0.50684143),
        ]:
            assert summary[phase]["count"] == 3208
            assert summary[phase]["nll"] == pytest.approx({"parent": parent_loss, "control": control_loss}, abs=2e-6)


def test_batch_audit_counts_legal_drift_and_flips():
    audit = dict(choices=0, legal_logits=0, flips=0, violations=0, max_abs=0.)
    dense = torch.tensor([[1., 0., -torch.inf]])
    selected = torch.tensor([[0., 1., -100.]])
    mask = torch.tensor([[True, True, False]])
    labels = torch.tensor([0])
    for logits in (dense, selected, dense):
        t.check_batch(logits, dense, mask, labels, audit)
    assert audit == dict(choices=3, legal_logits=6, flips=1, violations=2, max_abs=1.)
    with pytest.raises(ValueError, match="illegal setup label"):
        t.check_batch(selected, dense, mask, torch.tensor([2]), audit)
    with pytest.raises(ValueError, match="illegal setup choice"):
        t.check_batch(selected, selected, ~mask, torch.tensor([2]), audit)
    selected[0, 0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        t.check_batch(selected, dense, mask, labels, audit)
