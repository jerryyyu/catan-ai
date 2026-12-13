from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_stop_transfer import read, summarize  # noqa: E402


def fork(seat, moves, winners, turn=40):
    return dict(
        turn=turn,
        moves=moves,
        outcomes={k: dict(winner=seat if k in winners else (seat + 1) % 4) for k in ("t12s", "zero", "mean")},
    )


def test_fixed_subset_and_board_pairing():
    stop = "end_turn"
    go = "bank_trade"
    rows = [
        dict(
            forks=[
                fork(0, [stop, go, go], ["t12s", "mean"], 43),
                fork(1, [stop, go, stop], ["t12s", "mean"], 44),
                fork(2, [go, stop, go], ["zero"]),
                None,
            ]
        ),
        dict(forks=[None] * 4),
    ]
    parts = summarize(rows, ("t12s", "zero", "mean"))
    assert parts["stop"]["slots"] == 2
    assert parts["stop"]["third_stops"] == 1
    assert parts["stop"]["mean_minus_zero"]["lift"] == 0.25
    assert parts["stop"]["mean_minus_zero"]["low"] == pytest.approx(0.25 - 1.959964 * 0.25)
    assert parts["stop_first_round"]["slots"] == parts["stop_later"]["slots"] == 1
    assert parts["reverse"]["mean_minus_zero"]["net"] == -1
    assert parts["all"]["mean_minus_zero"]["net"] == 1


def test_discovery_move_order():
    rows = [
        dict(
            forks=[
                dict(
                    turn=42,
                    moves=["end_turn", "end_turn", "build_road"],
                    outcomes=dict(native=dict(winner=0), zero=dict(winner=1), t12s=dict(winner=0)),
                ),
                None,
                None,
                None,
            ]
        ),
        dict(forks=[None] * 4),
    ]
    parts = summarize(rows, ("t12s", "native", "zero"))
    assert parts["stop"]["native_minus_zero"]["net"] == 1
    assert parts["stop_later"]["slots"] == 0


def test_reject_changed_pin(tmp_path):
    file = tmp_path / "data"
    file.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        read(file, "0" * 64)


def test_full_transfer(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from scripts import joint_mean_audit as audit, joint_stop_transfer as transfer

    def write(name, data):
        raw = json.dumps(data).encode()
        (tmp_path / name).write_bytes(raw)
        return sha256(raw).hexdigest()

    start = dict(
        **audit.expected_manifest(),
        binaries=dict(
            engine_backend=sha256(b"cython").hexdigest(),
            engine_binary="a" * 64,
            scoring_binary="b" * 64,
            tiles_binary="c" * 64,
        ),
        parameters="d" * 64,
    )
    monkeypatch.setattr(transfer, "START", write("start.json", start))
    f = dict(
        turn=42,
        seat=0,
        groups=[0, 1, 0],
        moves=["end_turn", "bank_trade", "end_turn"],
        unique=2,
        outcomes={k: dict(winner=int(k == "zero"), turns=61) for k in audit.panel.ARMS},
    )
    rows = [
        dict(
            seed=i,
            winner=1,
            turns=60,
            precision=audit.panel.base.PRECISION,
            forks=[f if i % 2 else None, None, None, None],
            timings=[[0.1, 0.2, 3]],
        )
        for i in range(15850000, 15851024)
    ]
    files = {str(r["seed"]) + ".json": write(str(r["seed"]) + ".json", r) for r in rows}
    done = write("DONE.json", dict(**start, files=files, result=audit.panel.summary(rows), seconds=3))
    verified = audit.audit(tmp_path, transfer.START, done)
    pin = write("audit.json", verified)
    data = transfer.report(tmp_path, done, tmp_path / "audit.json", pin)
    assert data["replicated"] and data["breakdown"]["stop"]["third_stops"] == 512
    wrong = write("audit.json", dict(verified, slots=512))
    with pytest.raises(ValueError, match="audit mismatch"):
        transfer.report(tmp_path, done, tmp_path / "audit.json", wrong)
