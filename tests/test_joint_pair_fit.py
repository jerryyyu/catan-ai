# ruff: noqa: E402
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_pair_fit as p
from catan_ai.engine import Game
from catan_ai.unified_graph import GraphPolicyValue, topology


def data():
    seed = p.FIRST
    row = dict(
        seed=seed,
        turns=88,
        winner=1,
        precision=p.source.base.PRECISION,
        records=[
            dict(
                seat=0,
                turn=50,
                kind="between",
                plans=[[dict(type="bank_trade")], [dict(type="build_city")]],
                labels=[0.0, 1.0],
            )
        ],
    )
    x = torch.zeros(2, p.GLOBAL + 1, p.FEATURES)
    x[:, p.GLOBAL, 9] = 0.5
    x[0, 0, 2] = 1.0
    d = {
        0: dict(
            graph=x,
            history=torch.zeros(2, 48, dtype=torch.long),
            weights=torch.eye(2),
            wins=torch.zeros(2),
            labels=torch.tensor([0.0, 1.0]),
        )
    }
    return row, d


def test_boundaries():
    row, d = data()
    assert len(list(p.board(p.FIRST, row, d))) == 1
    d[0]["graph"][0, p.GLOBAL - 1, 10] = 1.0
    with pytest.raises(ValueError, match="features"):
        list(p.board(p.FIRST, row, d))
    row, d = data()
    d[0]["labels"].zero_()
    with pytest.raises(ValueError, match="alignment"):
        list(p.board(p.FIRST, row, d))
    row["records"][0]["kind"] = "stop"
    with pytest.raises(ValueError, match="plans"):
        list(p.board(p.FIRST, row, d))


def test_cache_and_fit():
    with torch.random.fork_rng():
        torch.manual_seed(172)
        model = GraphPolicyValue(topology(Game.new(list("abcd"), 172).board), width=16).eval().requires_grad_(False)
        original = model.value.weight.clone()
        rows = list(p.board(p.FIRST, *data()))
        train = p.cache(model, rows * 65)
        assert len(train) == 65 and train[-1][2].shape == (2, 16)
        torch.testing.assert_close(train[0][2], train[-1][2])
        heads = p.fit(model.value, train)
        repeat = p.fit(model.value, train)
        for k, h in heads.items():
            assert torch.equal(h.weight, repeat[k].weight)
            assert not torch.equal(h.weight, original)
        assert torch.equal(model.value.weight, original)


def test_gate_and_board_split():
    seeds = np.repeat(np.arange(p.FIRST + 384, p.FIRST + 512), 2)
    kinds = ["between", "stop"] * 128
    base = np.full((256, 2), 0.2)
    metrics = dict(ordinary=base, parent=base, paired=base * 0.98)
    assert p.report(seeds, kinds, metrics)["replicate"]
    metrics["paired"][:, 0] = 0.201
    assert not p.report(seeds, kinds, metrics)["replicate"]
    metrics["paired"][:, 0] = 0.2
    metrics["paired"][:128, 1] = 0.3
    metrics["paired"][128:, 1] = 0.09
    r = p.report(seeds, kinds, metrics)
    assert r["tests"]["ordinary"]["gain"] > 0 and not r["replicate"]
    seeds[0] -= 1
    with pytest.raises(ValueError, match="validation"):
        p.report(seeds, kinds, metrics)


def test_seal_and_coverage(tmp_path):
    import json
    from hashlib import sha256

    def write(name, obj):
        raw = json.dumps(obj).encode()
        (tmp_path / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    start = dict(
        source=dict(head=p.HEAD, dirty=False),
        backend="cython",
        design=p.source.CFG,
        declaration=p.source.sha256(p.source.SPEC),
    )
    files = {"start.json": write("start.json", start)}
    for seed in range(p.FIRST, p.FIRST + 512):
        for suffix in ("pt", "json"):
            files[f"{seed}.{suffix}"] = "0" * 64
    done = dict(**start, files=files, coverage=False, truncated=0)
    pin = write("DONE.json", done)
    with pytest.raises(ValueError, match="coverage"):
        p.read(tmp_path, pin)
    done["coverage"] = True
    newpin = write("DONE.json", done)
    with pytest.raises(ValueError, match="changed DONE"):
        p.read(tmp_path, pin)
    write(f"{p.FIRST}.json", {})
    with pytest.raises(ValueError, match="changed 15910000"):
        p.read(tmp_path, newpin)
