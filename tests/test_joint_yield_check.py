from pathlib import Path
import sys
import pytest

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "src")]
torch = pytest.importorskip("torch")
from scripts import joint_yield_check as audit  # noqa: E402


def point(x, y, z):
    return dict(x=x, y=y, z=z)


def test_public_coordinates_repeated_numbers_and_robber():
    center = point(0, 0, 0)
    east = point(1, -1, 0)
    desert = point(-1, 1, 0)
    board = dict(
        tiles=[
            dict(terrain="forest", number=6, location=center),
            dict(terrain="fields", number=6, location=east),
            dict(terrain="desert", location=desert),
        ]
    )
    vertex = point(1, 0, 0)
    events = [
        dict(type="setupSettlementPlaced", player="b", vertex=vertex),
        dict(type="turnEnded", player="a"),
        dict(type="cityBuilt", player="b", vertex=vertex),
        dict(type="knightPlayed", location=east),
        dict(type="turnEnded", player="b"),
        dict(type="robberMoved", location=center),
        dict(type="turnEnded", player="c"),
    ]
    truth = torch.zeros(3, 4, 11)
    truth[0, 1, [1, 3, 10]] = 5
    truth[1, 0, [1, 8]] = 10
    truth[2, 3, [3, 6]] = 10
    truth[1, 0, 10] = truth[2, 3, 10] = 5
    torch.testing.assert_close(audit.expected(board, list("abcd"), events), truth / 36)


def test_changed_receipt_rejected_before_decoding(tmp_path):
    (tmp_path / "DONE.json").write_text("{}")
    with pytest.raises(ValueError, match="changed parent"):
        audit.check(tmp_path, tmp_path, tmp_path)
