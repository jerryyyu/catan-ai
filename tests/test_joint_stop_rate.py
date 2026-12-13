import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_stop_score as m  # noqa: E402


CONFIG = {
    "attention": "selected global queries for training, dense DEV",
    "batch": 128,
    "bootstrap": 4000,
    "clip": 1.0,
    "games_per_block": 64,
    "lr": 2e-05,
    "max_regression": 0.01,
    "min_brier_gain": 0.005,
    "optimizer": "constant AdamW, all parameters",
    "seed": 172307,
    "weight_decay": 0.01,
    "weights": {"belief": 0.2, "placement_value": 0.5, "policy": 1.0, "value": 1.0},
}


@pytest.mark.parametrize("arm", ["slow_encoder", "cpu_shuffle", "slow_shuffle", "uniform_placement", "slow_input"])
def test_rate_identity(tmp_path, arm):
    shuffled = arm in ("cpu_shuffle", "slow_shuffle")
    audit = dict(
        arm=arm,
        revision=dict(head=m.ORDER_RATE if shuffled else m.RATE, dirty=False),
        parent=json.loads(m.fit.full.SPEC.read_bytes())["fit"]["receipt"],
        config=CONFIG,
        weights=CONFIG["weights"],
        backend="cython",
        device="cpu",
        rows=12800000,
        steps=100000,
        threads=1,
        window=4096 if shuffled else 64,
        prefix_sha256=m.PREFIX,
        order_sha256=m.MIXED if shuffled else m.PREFIX,
        declaration=7676549864 if shuffled else 7675165713,
    )
    if arm == "slow_input":
        audit.update(
            revision=dict(head="2d66ed925826f3d6b24908cf2495f41b1b33ebec", dirty=False),
            declaration=7677630992,
            input_lr=2e-6,
            other_lr=2e-5,
            input_modules=["project", "kind"],
        )
    if arm == "uniform_placement":
        audit.update(
            revision=dict(head="b03f8cee4cd1577730abb8138f3acaf31958bd0b", dirty=False),
            declaration=7677401724,
            placement_targets=262558,
            placement_batches=93012,
        )
    if arm in ("slow_encoder", "slow_shuffle"):
        audit.update(
            encoder_lr=2e-6,
            readout_lr=2e-5,
            encoder_modules="project kind node_position local history history_position global_attention".split(),
        )
    model = torch.nn.Linear(2, 1)

    def load(info, external=None):
        path = tmp_path / "snapshot.pt"
        torch.save(dict(audit=info, state_dict=model.state_dict()), path)
        receipt = dict(external or info, checkpoint=hashlib.sha256(path.read_bytes()).hexdigest(), elapsed=1)
        raw = json.dumps(receipt).encode()
        (tmp_path / "DONE.json").write_bytes(raw)
        return m.pilot(arm, tmp_path, hashlib.sha256(raw).hexdigest(), model)

    assert not load(audit).training
    if arm == "slow_input":
        changes = [
            dict(input_lr=2e-5),
            dict(other_lr=2e-6),
            dict(input_modules=["project"]),
            dict(input_modules=["project", "kind", "global_attention"]),
            dict(revision=dict(head=m.RATE, dirty=False)),
        ]
    elif arm == "uniform_placement":
        changes = [{key: audit[key] - 1} for key in ("placement_targets", "placement_batches")]
    else:
        changes = []
    for change in changes:
        altered = audit | change
        for embedded, external in ((altered, altered), (altered, audit), (audit, altered)):
            with pytest.raises(ValueError, match="pilot identity"):
                load(embedded, external)
    for change in (
        dict(encoder_lr=2e-5),
        dict(device="mps"),
        dict(window=128),
        dict(declaration=0),
        dict(order_sha256=m.PREFIX if shuffled else m.MIXED),
        dict(encoder_modules=["project"]),
        dict(revision=dict(head=m.BASE, dirty=False)),
    ):
        with pytest.raises(ValueError, match="pilot identity"):
            load(audit | change)
    with pytest.raises(ValueError, match="pilot identity"):
        load(audit | dict(readout_lr=1e-3), audit)
