"""value_corner: the corner layout covers every input, and the 12 symmetries move corner tokens as whole tokens."""
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import encoding_v3 as e  # noqa: E402
import value_corner as vc  # noqa: E402


def test_every_input_reaches_a_token():
    corner, tile, rel = vc.layout()
    _, players, glob = e.token_index()
    used = set(sum(corner, [])) | set(sum(tile, [])) | set(sum(players, [])) | set(glob)
    assert used == set(range(e.WIDTH + 1))
    assert {len(r) for r in corner} == {35}
    assert [int((rel == k).sum()) for k in (1, 2, 3, 4)] == [144, 114, 114, 84]


def test_symmetries_move_whole_corners():
    from catan_ai.engine import Game
    corner = [[c for c in r if c < e.WIDTH] for r in vc.layout()[0]]
    own = [frozenset(r) for r in corner]
    for p in e.symmetry_permutations(Game.new(list('abcd'), 0).board):
        moved = [[p[c] for c in r] for r in corner]
        for m in moved:
            k = own.index(frozenset(m))                             # the token's inputs come from one other corner
            src = corner[k]
            assert m[:20] == src[:20]                               # pieces, port, flags, distances keep their slots
            assert sorted(m[20:]) == sorted(src[20:])               # its roads: the same three, any starting slot


def test_params_near_s_and_boost_starts_neutral():
    torch = pytest.importorskip('torch')
    n = {}
    for k in 'SCB':
        torch.manual_seed(0)
        n[k] = vc.make_net(torch, k).eval()
    size = {k: sum(p.numel() for p in m.net.parameters()) for k, m in n.items()}
    assert abs(size['C'] / size['S'] - 1) < .05 and abs(size['B'] / size['S'] - 1) < .05
    n['B'].load_state_dict(n['C'].state_dict(), strict=False)
    x = torch.randn(4, e.WIDTH)
    with torch.no_grad():
        assert torch.allclose(n['B'](x)[0], n['C'](x)[0], atol=2e-6)
