from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_nine_audit as a  # noqa: E402


def fork():
    return dict(
        seat=1,
        turn=59,
        groups=[0, 0, 0],
        moves=["bank_trade"] * 3,
        lengths=[2, 2, 3],
        plan_groups=[0, 0, 2],
        unique=2,
        outcomes={k: dict(winner=1 if k == "blend" else 2, turns=73) for k in a.ARMS},
    )


def test_group_invariants():
    f = fork()
    assert a.validate(f, 1, 81) == [0, 0, 1]
    f["outcomes"]["raw"]["winner"] = 0
    with pytest.raises(ValueError):
        a.validate(f, 1, 81)


@pytest.mark.parametrize(
    "changes",
    [
        dict(lengths=[1, 1, 1]),
        dict(groups=[0, 1, 0]),
        dict(groups=[0, 0, -1]),
        dict(moves=["end_turn"] * 3, lengths=[0] * 3),
        dict(moves=["buy_development"] * 3, lengths=[1] * 3),
    ],
)
def test_bad_groups(changes):
    with pytest.raises(ValueError):
        a.validate(dict(fork(), **changes), 1, 81)


def test_sealed(tmp_path):
    pytest.importorskip("torch")
    from scripts import joint_nine_panel as producer

    def write(name, data):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    parameters = "d" * 64
    binaries = dict(
        engine_backend=sha256(b"cython").hexdigest(),
        engine_binary="a" * 64,
        scoring_binary="b" * 64,
        tiles_binary="c" * 64,
    )
    start = dict(a.manifest(parameters), binaries=binaries)
    assert start["design"] == producer.DESIGN
    assert start["release"] == list(producer.base.RELEASES[producer.base.PRIMARY])
    pin = write("start.json", start)
    rows = []
    for i in range(2048):
        f = fork() if i % 2 else None
        if i % 4 == 1:
            f.update(groups=[0, 0, 2], moves=["bank_trade", "bank_trade", "end_turn"], lengths=[2, 2, 0])
        rows.append(
            dict(
                seed=15900000 + i,
                visits=[0, 1, 0, 0],
                menus=[0, 1, 0, 0],
                turns=82,
                seconds=1.0,
                winner=0,
                forks=[None, f, None, None],
            )
        )
    files = {f"{r['seed']}.json": write(f"{r['seed']}.json", r) for r in rows}
    done = dict(start, start=pin, files=files, result=producer.summary(rows), seconds=3)
    seal = write("DONE.json", done)
    report = a.audit(tmp_path, pin, seal, parameters)
    assert report["result"]["advance"]
    assert report["result"]["tests"]["calibrated"]["lift"] == 0.125
    assert report["descriptive"]["raw"]["changed_suffix"]["blend_only"] == 512
    with pytest.raises(ValueError, match="manifest"):
        a.audit(tmp_path, pin, seal, "e" * 64)
    done["result"]["advance"] = False
    with pytest.raises(ValueError, match="gate"):
        a.audit(tmp_path, pin, write("DONE.json", done), parameters)
    write("15900000.json", {})
    with pytest.raises(ValueError, match="changed"):
        a.audit(tmp_path, pin, write("DONE.json", done), parameters)
