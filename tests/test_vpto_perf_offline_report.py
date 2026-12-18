import json
import pytest
from scripts import vpto_perf_offline_report as r


def test_measured_counts_and_rates():
    d = r.load()
    assert d["seals"] == r.SEALS
    times, writes, counts = r.self_play(d["short"])
    assert counts == [8, 152]
    assert [round(152 / (sum(t) + w), 4) for t, w in zip(zip(*times), writes)] == [2.8135, 4.5741, 4.9441]
    times, writes, counts, _ = r.mixed(d)
    assert counts == [20, 1390, 30050]
    assert [round(30050 / (sum(t) + w), 3) for t, w in zip(zip(*times), writes)] == [232.496, 298.581]


@pytest.mark.parametrize("key", ["rows", "book", "replay"])
def test_changed_self_record(key):
    lines = r.load()["short"]
    g = json.loads(lines[0][5:])
    g[key] = "0" * 64
    lines[0] = "GAME " + json.dumps(g)
    with pytest.raises(ValueError, match="drift"):
        r.self_play(lines)


@pytest.mark.parametrize("key", ["npz", "replays.jsonl.gz", "search.npz", "search.jsonl.gz"])
def test_archive_drift(key):
    d = r.load()
    d["records"][1][0]["sha256"][key] = "0" * 64
    with pytest.raises(ValueError):
        r.mixed(d)


def test_reversed_pair():
    d = r.load()
    d["mixed"][:2] = d["mixed"][:2][::-1]
    with pytest.raises(ValueError, match="schedule"):
        r.mixed(d)


def test_nonfinite_writer():
    d = r.load()
    i = next(i for i, l in enumerate(d["mixed"]) if l.startswith("writer "))
    d["mixed"][i] = "writer 0 main nan"
    with pytest.raises(ValueError, match="time"):
        r.mixed(d)
