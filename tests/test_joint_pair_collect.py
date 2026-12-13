# ruff: noqa: E402
import os
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
torch = pytest.importorskip("torch")
from scripts import joint_pair_collect as c


def test_contrasts():
    world = SimpleNamespace(winner=None, phase="actions", current=1, legal_actions=lambda seat: [dict(type="end_turn")])
    unfinished = SimpleNamespace(winner=None, phase="free_roads", current=1)
    a = [dict(type="bank_trade", give="ore")]
    b = [dict(type="bank_trade", give="wool")]
    buy = [dict(type="buy_development")]
    rows = [([], 9, world), (a, 5, world), (buy, 2, world), (b, 5, world), ([dict(type="build_road")], 7, unfinished)]
    assert c.select(rows, 1, "between") == (a, buy)
    assert c.select(rows, 1, "within") == (a, b)
    assert c.select(rows, 1, "stop") == (a, [])
    assert c.select(rows[:2], 1, "between") is None
    assert c.select(rows + [(buy, float("inf"), world)], 1, "between") is None
    with pytest.raises(ValueError, match="invalid"):
        c.select([(a, float("nan"), world)], 1, "stop")


def test_seats():
    start, n = c.CFG["seeds"]
    for seat in range(4):
        assert c.Counter(c.CFG["rotation"][(seed + seat) % 4] for seed in range(start, start + n)) == dict(
            between=256, within=128, stop=128
        )


def test_fixture(tmp_path):
    if os.getenv("PAIR_COLLECT_FIXTURE") != "1":
        pytest.skip("requires Cython and Hybrid158")
    row = c.collect(172, tmp_path)
    assert row["sha256"] == c.sha256(tmp_path / "172.pt")
    data = torch.load(tmp_path / "172.pt", weights_only=True, map_location="cpu")
    assert row["winner"] == 3 and row["turns"] == 71
    assert len(data) == len(row["records"]) > 0
    for rec in row["records"]:
        pair = data[rec["seat"]]
        assert pair["labels"].tolist() == rec["labels"]
        assert rec["kind"] == c.CFG["rotation"][rec["seat"]]
        assert not pair["graph"][:, -4:-1, 8:18].any()
        assert torch.allclose(pair["weights"].sum(1) + pair["wins"], torch.ones(2))
    print(row["precision"], [(r["seat"], r["kind"], r["turn"]) for r in row["records"]])
