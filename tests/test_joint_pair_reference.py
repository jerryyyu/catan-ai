# ruff: noqa: E402
import os
import sys
from pathlib import Path
import json
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_pair_reference as m


def test_board_resampling():
    seeds = np.arange(m.FIRST, m.FIRST + 128)
    labels = np.tile([0.0, 1.0], (128, 1))
    scores = dict(t12s=np.tile([0.6, 0.4], (128, 1)), paired=labels)
    metrics = m.compare(seeds, labels, scores)
    assert metrics["paired"]["choice_win"]["interval"] == [1.0, 1.0]
    assert metrics["paired"]["difference_mse"]["gain"] == pytest.approx(1.44)
    assert metrics["paired"]["brier"]["gain"] == pytest.approx(0.36)
    with pytest.raises(ValueError, match="labels"):
        m.compare(seeds - 1, labels, scores)
    with pytest.raises(ValueError, match="probabilities"):
        m.compare(seeds, labels, dict(t12s=labels * 2))


def test_runtime(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "input"
    previous = tmp_path / "checkpoints" / "planner_parameter.cython.json"
    previous.parent.mkdir()
    current = tmp_path / "current.json"
    monkeypatch.setattr(m.c.base, "CYTHON_PARAMETER_CHECKPOINT", current)

    def write(path, build, w):
        src = dict(engine_binary=build, scoring_binary=build)
        path.write_text(json.dumps(dict(source=src, weights=[w])))
        return dict(parameters=m.c.sha256(path), binaries=src, flags={}, release="same")

    a, b = write(previous, "a", 1), write(current, "b", 1)
    a["release"], b["release"] = ["same"], ("same",)
    m.verify_runtime(folder, a, b)
    altered = write(current, "b", 2)
    altered["release"] = b["release"]
    with pytest.raises(ValueError, match="identity"):
        m.verify_runtime(folder, a, altered)
    a["binaries"]["engine_binary"] = "other"
    with pytest.raises(ValueError, match="binary"):
        m.verify_runtime(folder, a, b)


def test_replay():
    if not os.getenv("PAIR_REFERENCE_FIXTURE"):
        pytest.skip("requires archived local 172 fixture")
    folder = Path(os.environ["PAIR_REFERENCE_FIXTURE"])
    start = json.loads((folder / "start.json").read_bytes())
    m.verify_runtime(folder, start, m.c.manifest(1))
    row = json.loads((folder / "172.json").read_bytes())
    assert row["sha256"] == m.c.sha256(folder / "172.pt")
    data = torch.load(folder / "172.pt", weights_only=True)
    values = m.replay(172, row, data)
    assert len(values) == 4
    for rec, (p, q) in zip(row["records"], values, strict=True):
        assert 0 <= p <= 1 and 0 <= q <= 1
        if rec["kind"] != "stop":
            assert p >= q
