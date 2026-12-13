from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_mean_audit as a  # noqa: E402


def fork():
    return dict(
        turn=42,
        seat=0,
        groups=[0, 1, 0],
        moves=["bank_trade", "end_turn", "bank_trade"],
        unique=3,
        outcomes={k: dict(winner=0 if k == "mean" else 1, turns=55) for k in a.panel.ARMS},
    )


def test_first_move_is_not_whole_plan():
    f = fork()
    a.validate(f)
    row = dict(forks=[f, None, None, None])
    rows = [row, dict(forks=[None] * 4)]
    data, boards = a.contrast(rows, "mean", "t12s")
    assert boards == [0.25, 0] and data["lift"] == 0.125
    assert data["parts"][0]["same_first"]
    f["groups"] = [0, 1, 2]
    a.validate(f)
    data, _ = a.contrast(rows, "mean", "t12s")
    assert not data["parts"][0]["same_first"]
    stop, _ = a.contrast(rows, "zero", "mean")
    assert stop["parts"] == [
        dict(a="end_turn", b="bank_trade", same_first=False, only_a=0, only_b=1, ties=0, contribution=-0.125)
    ]


def test_forged_forks():
    f = fork()
    with pytest.raises(ValueError, match="group"):
        a.validate(dict(f, unique=2))
    with pytest.raises(ValueError, match="stop"):
        a.validate(dict(f, moves=["end_turn", "build_road", "end_turn"]))
    with pytest.raises(ValueError, match="group"):
        a.validate(dict(f, groups=[0, 1, -1]))


def test_full_sealed_synthetic_inventory(tmp_path):
    def write(name, content):
        raw = json.dumps(content).encode()
        (tmp_path / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    m = a.panel
    binaries = dict(
        engine_backend=sha256(b"cython").hexdigest(),
        engine_binary="a" * 64,
        scoring_binary="b" * 64,
        tiles_binary="c" * 64,
    )
    start = dict(**a.expected_manifest(), binaries=binaries, parameters="d" * 64)
    start_pin = write("start.json", start)
    rows = [
        dict(
            seed=15850000 + i,
            winner=1,
            turns=60,
            precision=m.base.PRECISION,
            forks=[fork() if i % 2 else None, None, None, None],
            timings=[[0.1, 0.2, 3]],
        )
        for i in range(1024)
    ]
    hashes = {str(row["seed"]) + ".json": write(str(row["seed"]) + ".json", row) for row in rows}
    done = dict(**start, seconds=3, files=hashes, result=m.summary(rows))
    pin = write("DONE.json", done)
    with pytest.raises(ValueError, match="changed start"):
        a.audit(tmp_path, "0" * 64, pin)
    for field, value in [
        ("workers", 7),
        ("backend", "python"),
        ("flags", {}),
        ("source", dict(head="old", dirty=False)),
    ]:
        bad = {**start, field: value}
        with pytest.raises(ValueError, match="invalid manifest"):
            a.audit(tmp_path, write("start.json", bad), write("DONE.json", {**done, field: value}))
    write("start.json", start)
    write("DONE.json", done)
    result = a.audit(tmp_path, start_pin, pin)
    assert result["descriptive"]["mean-t12s"]["blend_choices"]["third_plan"]["only_a"] == 512
    assert result["no_fork"] == 3584 and result["descriptive"]["mean-zero"]["lift"] == 0.125
    assert result["descriptive"]["zero-t12s"]["lift"] == 0
    done["result"]["advance"] = False
    with pytest.raises(ValueError, match="summary"):
        a.audit(tmp_path, start_pin, write("DONE.json", done))
    write("15850000.json", {})
    with pytest.raises(ValueError, match="changed"):
        a.audit(tmp_path, start_pin, write("DONE.json", done))


def test_blend_reuses_component():
    for index, key in enumerate(("t12s", "zero")):
        f = fork()
        f["groups"][2] = index
        f["moves"][2] = f["moves"][index]
        f["outcomes"]["mean"] = f["outcomes"][key]
        f["unique"] = 2
        a.validate(f)
        data, _ = a.contrast([dict(forks=[f, None, None, None])], "mean", key)
        assert data["blend_choices"][key]["ties"] == 1


def test_shared_component_plan_cannot_be_labelled_as_blend_reuse():
    f = dict(fork(), groups=[0, 0, 2], moves=["bank_trade", "bank_trade", "end_turn"], unique=2)
    a.validate(f)
    data, _ = a.contrast([dict(forks=[f, None, None, None])], "mean", "zero")
    assert data["blend_choices"]["blend_only"]["only_a"] == 1
