from collections import Counter
from unittest.mock import Mock
import pytest
from scripts import joint_pilot_labels as p


def test_split():
    games = [m for i in range(32) for m in p.expected(i).values()]
    assert Counter(m["role"] for m in games) == {"train": 6144, "dev": 2048}
    assert len({(m["seed"], m["pattern"], m["role"]) for m in games}) == 2048
    assert {(m["seed"], m["rotation"]) for m in games} == {(s, r) for s in range(15920000, 15922048) for r in range(4)}


def test_assignment(tmp_path):
    files = p.expected(0)
    for m in files.values():
        m["ends"] = 1
    key = next(iter(files))
    files[key]["role"] = "dev"
    f = tmp_path / "shard.json"
    p.t.write(f, dict(index=0, files=files))
    with pytest.raises(ValueError, match="assignment"):
        p.manifest(tmp_path, 0, p.t.sha256(f))
    with pytest.raises(ValueError, match="changed input"):
        p.manifest(tmp_path, 0, "0" * 64)


def test_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(p, "environment", lambda: None)
    worker = Mock(identity="teacher")
    monkeypatch.setattr(p.t, "runtime", lambda: worker)
    monkeypatch.setattr(p.t, "labels", lambda *args: [dict(policy="H", values=[0.25] * 4, winner_relative=0)])
    files = dict(list(p.expected(0).items())[:1])
    monkeypatch.setattr(p, "expected", lambda i: files)
    name, m = next(iter(files.items()))
    f = tmp_path / name
    f.write_text("{}")
    m.update(ends=1, bytes=2, sha256=p.t.sha256(f))
    shard = tmp_path / "shard.json"
    p.t.write(shard, dict(index=0, files=files))
    job = (tmp_path, tmp_path / "out", 0, p.t.sha256(shard), "teacher")
    pin = p.process(job)
    assert p.check(job, pin) == 1
    worker.close.assert_called_once()
    (job[1] / name).write_text("{}")
    with pytest.raises(ValueError, match="changed file"):
        p.check(job, pin)
    with pytest.raises(ValueError, match="teacher identity"):
        p.process((tmp_path, tmp_path / "bad", 0, job[3], "different"))
    assert worker.close.call_count == 2
