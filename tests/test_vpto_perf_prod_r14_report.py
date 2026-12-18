import gzip
import json

import pytest

from scripts import vpto_perf_prod_r14_report as r


def test_sealed_comparison():
    data = r.load()
    assert list(data) == [0, 2, 5]
    for pairs in data.values():
        assert len(pairs) == 8
        assert sum(len(warm["samples"]) for _, warm in pairs) == 4006
        assert all(cold["first_ms"] > cold["ready_ms"] > 0 and warm["wall"] > 0 for cold, warm in pairs)


@pytest.mark.parametrize(
    "run,name",
    [
        ("r14serial-2348", "fresh_0_0.json"),
        ("r14serial-2348", "warm_5_7.json"),
        ("r14warm-2345", "-1_3_1.json"),
        ("r14warm-2345", "SHA256SUMS"),
    ],
)
def test_tamper(run, name):
    data = json.loads(gzip.decompress(r.FIXTURE.read_bytes()))
    data[run][name] += " "
    with pytest.raises(ValueError):
        r.verify(data)


def test_no_extra_files():
    data = json.loads(gzip.decompress(r.FIXTURE.read_bytes()))
    data["r14serial-2348"]["extra"] = ""
    with pytest.raises(ValueError):
        r.verify(data)


def test_unequal_boards_with_missing_and_repeated_clusters():
    np = pytest.importorskip("numpy")
    boards = [[5.0, 5.0], [0.5], [20.0, 2.0, 1.0, 3.0]]
    draws = [[0, 3, 0], [2, 0, 1], [1, 1, 1], [0, 0, 3]]
    direct = [
        np.percentile(np.concatenate([b for n, b in zip(counts, boards) for _ in range(n)]), [50, 95, 99])
        for counts in draws
    ]
    np.testing.assert_allclose(r.pooled(boards, np.asarray(draws)), direct)
