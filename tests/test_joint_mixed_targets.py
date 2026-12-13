import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts import joint_mixed_targets as m  # noqa: E402


def example():
    meta = dict(seed=42, rotation=3, pattern="HGGG", role="train", ends=2)
    record = dict(
        game=dict(seed=42, rotation=3, winner_position=0, turn_order=list("abcd"), truncated=False),
        pattern="HGGG",
        ends=[[0, 3], [2, 0]],
        log=[("d", dict(type="endTurn")), ("a", dict(type="roll")), ("a", dict(type="endTurn"))],
    )
    rows = [
        dict(index=i, actor=a, winner_relative=(-a) % 4, policy=p, values=[v] * 4, observation="a" * 64)
        for i, a, p, v in [(0, 3, "H", 0.15), (2, 0, "G", 0.35)]
    ]
    return record, meta, dict(input=meta.copy(), rows=rows)


def test_constant_mass_and_relative_seat():
    ends, hard, mixed = m.targets(*example())
    assert ends.tolist() == [[0, 3], [2, 0]]
    assert hard.argmax(1).tolist() == [1, 0]
    np.testing.assert_array_equal(mixed, 0.75 * hard + 0.25 / 4)
    assert hard.dtype == mixed.dtype == np.float32
    torch = pytest.importorskip("torch")
    ce = torch.nn.functional.cross_entropy
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, -2.0, 0.0, 2.0]], requires_grad=True)
    expected = 0.75 * ce(logits, torch.tensor(hard)) + 0.25 * ce(logits, torch.full_like(logits, 0.25))
    got = ce(logits, torch.tensor(mixed))
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(torch.autograd.grad(got, logits)[0], torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("bad", [[0] * 4, [0.1] * 3, [float("nan")] * 4, [1.2] * 4, [-0.2] * 4])
def test_invalid(bad):
    record, meta, side = example()
    side["rows"][0]["values"] = bad
    with pytest.raises(ValueError, match="invalid teacher"):
        m.targets(record, meta, side)


def test_split_and_alignment():
    record, meta, side = example()
    for k, v in dict(actor=2, index=1, policy="G", winner_relative=2).items():
        with pytest.raises(ValueError, match="misaligned"):
            m.targets(record, meta, dict(side, rows=[{**side["rows"][0], k: v}, side["rows"][1]]))
    with pytest.raises(ValueError, match="missing"):
        m.targets(record, meta, dict(side, rows=side["rows"][1:]))
    meta["role"] = side["input"]["role"] = "dev"
    with pytest.raises(ValueError, match="wrong training"):
        m.targets(record, meta, side)


def test_training_shard_skips_dev_and_binds_files(tmp_path, monkeypatch):
    pilot = m.pilot
    key = "shard-00"
    folder = tmp_path / "games"
    labels = tmp_path / "labels"
    for root in (folder, labels):
        (root / key).mkdir(parents=True)

    def save(path, obj):
        pilot.t.write(path, obj)
        return pilot.t.sha256(path)

    files = {}
    pins = {}
    for name, job in pilot.expected(0).items():
        rec, _, side = example()
        rec["game"].update(seed=job["seed"], rotation=job["rotation"])
        rec["pattern"] = job["pattern"]
        for row in side["rows"]:
            row["policy"] = job["pattern"][(row["actor"] - job["rotation"]) % 4]
        # DEV files deliberately absent. They must never be opened by a TRAIN reader.
        meta = files[name] = dict(job, ends=2, sha256="absent")
        pins[name] = "absent"
        if job["role"] == "train":
            meta["sha256"] = save(folder / key / name, rec)
            side["input"] = meta
            pins[name] = save(labels / key / name, side)
            last = labels / key / name
    source = save(folder / key / "shard.json", dict(index=0, files=files))
    pin = save(labels / key / "shard.json", dict(index=0, input=source, files=pins))
    done = save(
        labels / "DONE.json",
        dict(
            source=dict(head=m.LABELS, dirty=False),
            capture="capture",
            control="control",
            replay=pilot.t.REPLAY,
            teacher="teacher",
            backend="cython",
            shards={key: pin},
        ),
    )
    monkeypatch.setattr(pilot, "archive", lambda *args: ({key: source}, "teacher"))
    args = (folder, labels, "capture", done, "control", None, 0)
    result = m.training_shard(*args)
    assert len(result) == 192 and len({s for s, r in result}) == 48
    last.write_text("{}")
    with pytest.raises(ValueError, match="changed input"):
        m.training_shard(*args)
