import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_stop_score as m  # noqa: E402


def test_identity_and_mass():
    x = torch.zeros(2, m.fit.GLOBAL + 1, m.fit.FEATURES)
    x[:, m.fit.GLOBAL, 9] = 0.4
    h = torch.zeros(2, m.fit.HISTORY, dtype=torch.long)
    w = torch.eye(2)
    v = torch.zeros(2)
    m.validate(x, h, w, v, 40)
    for node, col in ((m.fit.GLOBAL - 1, 8), (m.fit.GLOBAL - 3, 17), (m.fit.GLOBAL, 11)):
        unsafe = x.clone()
        unsafe[0, node, col] = 1.0
        with pytest.raises(ValueError):
            m.validate(unsafe, h, w, v, 40)
    with pytest.raises(ValueError):
        m.validate(x, h, w * 0.5, v, 40)
    with pytest.raises(ValueError):
        m.validate(x, h, w, v, 41)


def test_direction_and_ties():
    rows = [dict(seed=m.s.FIRST + i, labels=[0, 1], parent=[0.4, 0.4], control=[0.1, 0.2]) for i in range(128)]
    result = m.report(rows, "control", "parent")
    assert result["baseline"] == dict(stops=0, ties=128)
    assert result["pilot"] == dict(stops=128, ties=0)
    assert result["win_delta"]["ci95"] == [1, 1] and result["stop_delta"]["mean"] == 1


def test_labels_absent(monkeypatch):
    def inspect(model, batch):
        [(game, [pair])] = batch
        assert game == dict(seed=1, rows=[dict(kind="road")])
        assert pair[-1].tolist() == [0, 0]

    monkeypatch.setattr(m.s, "score_batch", inspect)
    m.score(
        None, [(dict(seed=1, winner=1, rows=[dict(kind="road", labels=[1, 1], outcome=[0.1, 0.2])]), [(1, 2, 3, 4)])]
    )


@pytest.mark.skipif("STOP_CONTROL" not in os.environ, reason="sealed control and #405 fixture required")
def test_control_and_original():
    folder = Path(os.environ["STOP_CONTROL"])
    pin = "c0c71fb241ba2c17db9a3c3e998ea53d3f6920da6c70a5e1a50551a907917432"
    cached = m.fit.full.field.load("runs/u500", m.fit.full.SPEC)
    before = cached.value.weight.detach().clone()
    parent, original = m.baselines()
    assert torch.equal(before, cached.value.weight)
    assert torch.equal(before, parent.value.weight)
    assert not torch.equal(before, original.value.weight)
    assert parent.value.weight.data_ptr() != original.value.weight.data_ptr()
    control = m.pilot("control", folder, pin, parent)
    with pytest.raises(ValueError):
        m.pilot("shuffle", folder, pin, parent)
    _, games = m.replay.reference(Path(os.environ["STOP_REFERENCE"]))
    seeds = range(m.s.FIRST, m.s.FIRST + 32)
    with m.s.ProcessPoolExecutor(2, mp_context=m.s.multiprocessing.get_context("spawn")) as pool:
        batch = [
            (games[k], m.replay.align(games[k], result)[1])
            for k, result in zip(seeds, pool.map(m.replay.replay, seeds), strict=True)
        ]
    raw = []
    for game, pairs in batch:
        for r, pair in zip(game["rows"], pairs, strict=True):
            m.validate(*(torch.from_numpy(a) for a in pair[:4]), r["turn"])
        raw.append((game, [pair[:4] for pair in pairs]))
    expected = [row for k in seeds for row in games[k]["rows"]]
    m.replay.check_scores(expected, m.score(original, raw))
    assert len(m.score(control, raw)) == len(expected) > 0
