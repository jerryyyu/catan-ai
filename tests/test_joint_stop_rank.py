from pathlib import Path
import os
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_stop_rank as r  # noqa: E402

ROAD = dict(type="buildRoad", vertices=[dict(x=-2, y=2, z=1), dict(x=-2, y=3, z=1)])


def test_keys():
    assert r.key(ROAD) == r.key(dict(type="buildRoad", edge=ROAD["vertices"][::-1]))
    bank = dict(type="tradeWithBank", offering={"wood": 4}, requesting={"ore": 1})
    assert r.key(bank) != r.key(dict(bank, offering={"wood": 3}))
    assert r.key(bank) != r.key(dict(bank, requesting={"wheat": 1}))


def test_margin():
    target = dict(type="build_road", edge=[2, 3])
    rows = [([], 1.0, None), ([target], 0.0, None), ([target, {}], 2.0, None)]
    assert r.margin(rows, target) == 1
    assert r.margin(rows, dict(type="bank_trade")) is None
    assert r.margin(rows + [([target], float("inf"), None)], target) == "win"
    with pytest.raises(ValueError):
        r.margin(rows[1:], target)


@pytest.mark.skipif(
    not Path("runs/mix0210.json").exists() or r.m.BACKEND != "cython" or os.getenv("CATAN_TILES_ACCEL") != "1",
    reason="local TRAIN fixture",
)
def test_real():
    record = r.pinned(Path("runs/mix0210.json"), "ca17824e61fe1f03d614eb595e9dab8ccec3cc9319c3b08156529707351f81d2")
    target = dict(index=154, actor=3, kind="BUILD_ROAD", policy="H", wire=ROAD)
    (row,) = r.replay(record, [target])
    assert row["stage"] == "scored" and row["single"]
    with pytest.raises(ValueError, match="wrong root"):
        r.replay(record, [dict(target, actor=0)])
