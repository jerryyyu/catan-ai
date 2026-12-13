from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
torch = pytest.importorskip("torch")
from scripts import joint_lineup_run as r  # noqa: E402


def test_binding():
    games = [[j["seed"], j["rotation"], 1] for j in r.lineup.schedule()]
    p = dict(
        source=dict(head=r.PRIMARY, dirty=False),
        parent=r.fit.FULL_MODEL,
        full=r.fit.pilot.FULL,
        control=r.fit.CONTROL,
        labels="l",
        config=r.fit.CONFIG,
        backend="cython",
        reference=r.fit.REFERENCE,
        report=dict(capture="c", games=2048, panels=dict(all=dict(boards=512, ends=8192))),
        training=games,
        rows=len(games),
    )
    r.validate(p, "c", "l")
    for edit in (
        dict(source=dict(head=r.PRIMARY, dirty=True)),
        dict(parent="x"),
        dict(labels="bad"),
        dict(report=dict(p["report"], capture="other")),
        dict(rows=0),
        dict(training=games[::-1]),
    ):
        with pytest.raises(ValueError):
            r.validate(dict(p, **edit), "c", "l")


def test_readouts(tmp_path):
    layer = torch.nn.Linear(3, 4).requires_grad_(False)
    original = layer.weight.clone()
    pairs = {arm: {k: torch.nn.Linear(3, 4) for k in ("outcome", "distilled")} for arm in ("pure", "mixed")}
    pins, heads = r.save_heads(layer, pairs, tmp_path)
    assert set(pins) == set(r.panel.ARMS)
    for arm, pair in pairs.items():
        for k, head in pair.items():
            name = f"{arm}_{k}"
            assert torch.equal(head.weight, heads[name].weight)
            assert not heads[name].weight.requires_grad
            assert r.t.sha256(tmp_path / f"{name}.pt") == pins[name]
    assert torch.equal(original, layer.weight)
    with pytest.raises(FileExistsError):
        r.save_heads(layer, pairs, tmp_path)


def test_pipeline(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import json
    import numpy as np

    t = r.t
    src = dict(head="fixture", dirty=False)
    monkeypatch.setattr(t, "source_revision", lambda: src)
    monkeypatch.setattr(r.fit, "runtime", lambda: None)
    monkeypatch.setattr(r, "ProcessPoolExecutor", lambda workers, mp_context: ThreadPoolExecutor(workers))
    monkeypatch.setitem(r.fit.CONFIG, "epochs", 1)
    model = torch.nn.Module()
    model.value = torch.nn.Linear(3, 4).requires_grad_(False)
    monkeypatch.setattr(r.fit, "parent", lambda f: model)
    root = tmp_path
    done = root / "DONE.json"
    done.write_text("{}")
    digest = t.sha256(done)
    monkeypatch.setattr(r.fit, "checkpoint", lambda f: done)
    monkeypatch.setattr(r.fit, "FULL_MODEL", digest)
    monkeypatch.setattr(t, "REPLAY", digest)
    games = [[j["seed"], j["rotation"], 1] for j in r.lineup.schedule()]
    primary = root / "primary.json"
    t.write(
        primary,
        dict(
            source=dict(head=r.PRIMARY, dirty=False),
            parent=digest,
            full=r.fit.pilot.FULL,
            control=r.fit.CONTROL,
            labels=digest,
            config=r.fit.CONFIG,
            backend="cython",
            reference=r.fit.REFERENCE,
            report=dict(capture=digest, games=2048, panels=dict(all=dict(boards=512, ends=8192))),
            training=games,
            rows=len(games),
        ),
    )

    def encode(args):
        i = args[-1]
        y = np.eye(4, dtype=np.float32)[np.arange(192) % 4]
        return games[i * 192 : (i + 1) * 192], (np.ones((192, 3), dtype=np.float32), y, 0.75 * y + 0.25 / 4)

    monkeypatch.setattr(r.fit, "encode", encode)
    monkeypatch.setattr(r.fit.student, "inputs", lambda steps: ())
    monkeypatch.setattr(r.fit.student, "frozen_features", lambda model: torch.ones((2, 3)))

    def evaluate(folder, pin, control, receipt, predict):
        scores = predict([])
        assert set(scores) == set(r.panel.ARMS)
        assert all(x.shape == (2, 4) for x in scores.values())
        return dict(all=dict(ends=8192))

    monkeypatch.setattr(r.panel, "evaluate", evaluate)
    out = root / "out"
    r.run(root, root, digest, root, digest, done, primary, t.sha256(primary), out, 2)
    result = json.loads((out / "DONE.json").read_text())
    assert result["capture"] == digest
    assert result["primary"] == t.sha256(primary)
    assert {k: len(v) for k, v in result["training"].items()} == {"pure": 768, "mixed": 768}
    assert "decision" not in result
