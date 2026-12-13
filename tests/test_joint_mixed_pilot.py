from collections import Counter, defaultdict
from pathlib import Path
import sys
import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
pytest.importorskip("torch")
from scripts import joint_mixed_pilot as m  # noqa: E402


def test_no_board_or_rng_leakage_and_lineup_balance():
    by_seed = defaultdict(list)
    slots = set()
    for i in range(32):
        jobs = m.shard(i)
        assert len(jobs) == 256
        for role, n in (("train", 24), ("dev", 8)):
            assert Counter(p for s, r, p, k in jobs if k == role and r == 0) == dict(
                HGGG=n, HHGG=n // 4, HGHG=n // 4, HHHG=n // 4, GGGG=n // 4
            )
        for s, r, p, k in jobs:
            by_seed[s].append((r, p, k))
            for j in range(4):
                v = m.control.c.arena.participant_seed(s, r, j)
                assert (v // 16, v // 4 % 4, v % 4) == (s, r, j)
                slots.add(v)
    assert set(by_seed) == set(range(15920000, 15922048)) and len(slots) == 32768
    for jobs in by_seed.values():
        assert [r for r, p, k in jobs] == list(range(4))
        assert len({(p, k) for r, p, k in jobs}) == 1
    assert m.shard(0)[0] == (15920042, 0, "HGGG", "train")
    assert m.shard(31)[-1] == (15922032, 3, "GGGG", "dev")
    with pytest.raises(ValueError):
        m.shard(32)


def test_exclude_training_and_dev():
    for role in ("train", "dev"):
        m.isolated({role: [("a", 15919999), ("b", 15922048)]})
        for s in (15920000, 15922047):
            with pytest.raises(ValueError, match="overlap"):
                m.isolated({role: [("a", s)]})


def test_qualification_must_match_control_and_teacher(tmp_path, monkeypatch):
    for name in ("teacher", "capture", "stock"):
        (tmp_path / name).mkdir()
    row = dict.fromkeys(m.control.FIELDS, 0)
    row.update(seed=101, rotation=2)
    name = "101-2.json"
    ref = m.write(tmp_path / "capture" / name, dict(game=row, ends=[[7, 3]]))
    meta = dict.fromkeys(("capture", "flags", "backend", "precision", "greedy", "release", "openhex"), "pinned")
    meta["capture"] = m.control.CAPTURE
    monkeypatch.setattr(m.control, "check", lambda folder: ({"files": {name: ref}, "ends": 1}, meta))
    monkeypatch.setattr(m, "schedule", lambda: [(101, 2, "HHGG")])
    start = m.write(
        tmp_path / "stock/start.json", dict(runtime=dict(meta, source=dict(head=m.CONTROL_HEAD, dirty=False)))
    )

    def verify(rows, policy):
        for path in ("stock/DONE.json", "teacher/DONE.json", f"teacher/{name}"):
            (tmp_path / path).unlink(missing_ok=True)
        digest = m.write(tmp_path / "stock/DONE.json", dict(start=start, rows=rows, truncated=0))
        side = m.write(
            tmp_path / "teacher" / name,
            dict(input=ref, seed=101, rotation=2, rows=[dict(index=7, actor=3, policy=policy)]),
        )
        pin = m.write(tmp_path / "teacher/DONE.json", dict(capture=m.control.CAPTURE, files={name: side}))
        monkeypatch.setattr(m, "TEACHER", pin)
        return m.qualify(tmp_path / "capture", tmp_path / "teacher", tmp_path / "stock", digest)

    assert verify([row], "H") == meta
    with pytest.raises(ValueError, match="alignment"):
        verify([row], "G")
    with pytest.raises(ValueError, match="control mismatch"):
        verify([dict(row, actions=1)], "H")
    with pytest.raises(ValueError):
        verify([], "H")


def test_shard_hash_and_missing_game(tmp_path):
    class Pool:
        def __init__(self, fail):
            self.fail = fail

        def map(self, fn, jobs):
            for i, (folder, s, r, p, _identity) in enumerate(jobs):
                if self.fail == "missing" and i == 255:
                    return
                name = f"{s}-{r}.json"
                pin = m.write(folder / name, dict(pattern=p))
                yield name, pin, 3, (folder / name).stat().st_size
                if self.fail == "corrupt" and i == 0:
                    (folder / name).write_text("bad")

    out = tmp_path / "ok"
    pin = m.collect(Pool(None), out, 0, {})
    files = m.control.pinned(out / "shard.json", pin)["files"]
    assert Counter(f["role"] for f in files.values()) == {"train": 192, "dev": 64}
    for failure in ("missing", "corrupt"):
        with pytest.raises(ValueError):
            m.collect(Pool(failure), tmp_path / failure, 0, {})
        assert not (tmp_path / failure / "shard.json").exists()
