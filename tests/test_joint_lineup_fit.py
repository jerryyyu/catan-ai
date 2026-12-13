from collections import Counter
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
torch = pytest.importorskip("torch")
from scripts import joint_lineup_fit as f  # noqa: E402


def test_schedule():
    groups = f.selection()
    jobs = [j for i in range(32) for j in f.fit.pilot.expected(i).values()]
    for arm, seeds in groups.items():
        rows = [j for j in jobs if j["seed"] in seeds]
        assert len(rows) == 768 and {j["role"] for j in rows} == {"train"}
        assert Counter(j["pattern"] for j in rows) == {p: 4 * n for p, n in f.QUOTAS[arm].items()}
        assert {(j["seed"], j["rotation"]) for j in rows} == {(s, r) for s in seeds for r in range(4)}
    assert set(groups["pure"]).isdisjoint(groups["mixed"])


def test_alignment():
    games = [[j["seed"], j["rotation"], 1] for j in f.schedule()]
    with pytest.raises(ValueError):
        f.ranges(games, 6143)
    with pytest.raises(ValueError):
        f.ranges(games[:-1], 6143)
    games[1] = games[0]
    with pytest.raises(ValueError):
        f.ranges(games, 6144)


def test_isolation_and_board_weight(monkeypatch):
    monkeypatch.setitem(f.fit.CONFIG, "epochs", 1)
    layer = torch.nn.Linear(3, 4).requires_grad_(False)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    initial = layer.weight.clone()
    groups = f.selection()
    games = [[j["seed"], j["rotation"], 1] for j in f.schedule()]

    def run():
        x = torch.ones(sum(n for _, _, n in games), 3)
        y = torch.zeros(len(x), 4)
        y[:, 0] = 1
        for s, span in f.ranges(games, len(x)).items():
            if s == groups["pure"][0]:
                y[span] = torch.tensor([0.0, 0.0, 1.0, 0.0])
            if s in groups["mixed"]:
                y[span] = torch.tensor([0.0, 1.0, 0.0, 0.0])
        return f.train(layer, games, x, y, 0.75 * y + 0.25 / 4)

    a = run()
    for game in games:
        if game[0] == groups["pure"][0]:
            game[2] = 8
    b = run()
    assert torch.equal(initial, layer.weight)
    for k in ("outcome", "distilled"):
        assert not torch.equal(a["pure"][k].weight, a["mixed"][k].weight)
        for arm in groups:
            torch.testing.assert_close(a[arm][k].weight, b[arm][k].weight)
