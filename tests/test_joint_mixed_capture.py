from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_mixed_capture as c  # noqa: E402


def test_distribution_and_nonwrapping_slot_seeds():
    jobs = c.schedule()
    assert len({(s, r) for s, r, _ in jobs}) == 256
    assert Counter(k for _, _, k in jobs) == dict(HGGG=128, HHGG=32, HGHG=32, HHHG=32, GGGG=32)
    for seed, r, _pattern in jobs:
        for slot in range(4):
            n = c.arena.participant_seed(seed, r, slot)
            assert (n // 16, n // 4 % 4, n % 4) == (seed, r, slot)
    for start in range(0, 256, 4):
        positions = [c.arena.seat_assignment(list(k), r) for _, r, k in jobs[start : start + 4]]
        assert all(seats.count("H") == jobs[start][2].count("H") for seats in zip(*positions, strict=True))


def test_rejects_silent_fallback():
    specs = [c.HYBRID, c.GREEDY, c.HYBRID, c.GREEDY]
    stats = dict(errors=0, native_fallbacks=0, replay_mismatches=0, actions=4)
    row = dict(
        healthy=True,
        truncated=False,
        rotation=1,
        seats=specs[::-1],
        winner_position=1,
        winner_spec=c.HYBRID,
        plugin_diagnostics={"0": stats, "2": stats.copy()},
        diagnostics=[[], [dict(candidate_ms=1)], [], [dict(candidate_ms=1)]],
    )
    row.update({k: [0] * 4 for k in ("defaults", "fallbacks", "reply_fallbacks", "bridge_errors", "rejected")})
    c.validate(row, specs, 1)
    stats["native_fallbacks"] = 1
    with pytest.raises(ValueError, match="fallback"):
        c.validate(row, specs, 1)
    with pytest.raises(ValueError, match="mismatched"):
        c.validate(row, specs, 0)


def test_local_reused_train(tmp_path):
    if c.BACKEND != "cython" or not c.catanrl.LOCAL_CRITIC.exists() or c.os.getenv("CATAN_TILES_ACCEL") != "1":
        pytest.skip("local Cython TRAIN fixture only")
    name, digest, n, size = c.capture(
        (tmp_path, 11608192, 3, "HGHG", c.catanrl.identity(c.catanrl.ROOT / "runs/external/catanrl", c.VARIANT))
    )
    assert n > 0 and size > 0 and c.sha256(tmp_path / name) == digest
    data = c.json.loads((tmp_path / name).read_bytes())
    assert data["ends"] == [
        [i, data["game"]["turn_order"].index(color)]
        for i, (color, a) in enumerate(data["log"])
        if a["type"] == "endTurn"
    ]
    data["game"]["action_trace_sha256"] = "bad"
    with pytest.raises(ValueError, match="trace"):
        c.replay(data["game"], data["log"])
