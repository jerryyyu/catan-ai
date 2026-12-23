import pytest

from scripts import vpto_perf_prod_r19_report as timing


@pytest.mark.parametrize("key", ["replay", "ta", "rankings", "p1y", "rows", "stats", "worker", "seed"])
def test_pair_mismatch(key):
    data = timing.load()
    data[1][key] = None
    with pytest.raises(ValueError):
        timing.validate(data)


def test_bad_phase_or_duration():
    for pair in (["invalid", 1], ["setup_settlement", float("nan")]):
        data = timing.load()
        data[1]["samples"][0] = pair
        with pytest.raises(ValueError):
            timing.validate(data)


def test_missing_manifest_file(tmp_path, monkeypatch):
    import hashlib

    (tmp_path / "SHA256SUMS").write_bytes(b"")
    (tmp_path / "rc").write_text("0")
    monkeypatch.setattr(timing, "SEAL", hashlib.sha256(b"").hexdigest())
    with pytest.raises(ValueError, match="rc"):
        timing.capture(tmp_path)


def test_weighted_percentile():
    np = pytest.importorskip("numpy")
    times = [[1, 20], [1, 7, 15, 22], [5]]
    games = [{"samples": [("actions", t) for t in board]} for board in times]
    freq = np.array([[1, 1, 1], [2, 0, 1], [0, 0, 3], [0, 3, 0]])
    expected = [np.percentile([t for n, board in zip(row, times, strict=True) for t in board * n], 95) for row in freq]
    np.testing.assert_allclose(timing.paired_p95(games, freq), expected)


def test_readout():
    np = pytest.importorskip("numpy")
    data = timing.load()
    result = timing.report(data)
    for k in timing.ARMS:
        games = [g for g in data if g["fast"] == k]
        samples = [t for g in games for _, t in g["samples"]]
        arm = result["arms"][k]
        assert len(samples) == arm["p50_p95_p99"]["all"]["n"]
        np.testing.assert_allclose(arm["p50_p95_p99"]["all"]["ms"], np.percentile(samples, [50, 95, 99]))
        assert arm["games_per_worker_second"] == pytest.approx(
            6 / sum(g["wall"] + g["prep"] + g["cleanup"] for g in games)
        )
    assert set(result["changes"]) == {"0->4", "0->7", "4->7"}
