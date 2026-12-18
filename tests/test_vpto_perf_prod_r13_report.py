import gzip
import json
import pytest
from scripts import vpto_perf_prod_r13_report as m


def bundle():
    return json.loads(gzip.decompress(m.FIXTURE.read_bytes()))


@pytest.mark.parametrize("name", ["SHA256SUMS", "0_0_0.json", "rc"])
def test_corrupt(name):
    b = bundle()
    b[m.WARM][name] += " "
    with pytest.raises(ValueError):
        m.verify(b)


@pytest.mark.parametrize(
    ("name", "key", "value", "message"),
    [
        ("fresh_5_2.json", "first_ms", 0, "cold"),
        ("fresh_0_1.json", "pid", None, "workers"),
        ("0_2_0.json", "samples", [], "phase order"),
        ("1_0_1.json", "replay", "", "replay"),
        ("2_5_1.json", "usage", [], "usage"),
        ("2_5_1.json", "info", {}, "kernels"),
        ("1_2_0.json", "play_started", 0, "rotation"),
        ("2_0_3.json", "wall", float("inf"), "duration"),
    ],
)
def test_mismatch(name, key, value, message):
    b = bundle()
    files = b[m.COLD if name.startswith("fresh") else m.WARM]
    if key == "pid":
        value = json.loads(files["fresh_0_0.json"])["pid"]
    files[name] = json.dumps(dict(json.loads(files[name]), **{key: value}))
    with pytest.raises(ValueError, match=message):
        m.validate(b)


def test_report(capsys):
    pytest.importorskip("numpy")
    m.report()
    text = " ".join(capsys.readouterr().out.split())
    assert "0 games/s 0.5522" in text
    assert "2 to 5 speed 1.194" in text
    assert "0.676 8.861 21.647" in text
    assert "actions 3717" in text
