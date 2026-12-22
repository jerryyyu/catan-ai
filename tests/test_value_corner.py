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


def test_train_score_and_compare_end_to_end(tmp_path):
    """The whole declared path on tiny data through the command line, S / M / L in one run and C / B in another."""
    pytest.importorskip('torch')
    import json
    import subprocess
    rng = np.random.default_rng(0)
    ic = vc.vs.int_columns()
    (tmp_path / 'root').mkdir()
    for stem in ('a', 'b', 'v', 't'):
        n = 5000 if stem in 'ab' else 400
        x = np.zeros((n, e.WIDTH), np.float16)
        x[:, ic] = rng.integers(0, 2, (n, int(ic.sum())), dtype=np.uint8)
        np.savez(tmp_path / 'root' / f'{stem}.npz', x=x, y=rng.integers(0, 2, n).astype(np.uint8), game=np.arange(n) // 8,
                 turn=rng.integers(0, 90, n), lineup=rng.integers(0, 3, n), bot=rng.integers(0, 2, n),
                 final_vp=rng.integers(2, 10, (n, 4)).astype(np.uint8), rank=rng.integers(1, 5, n).astype(np.uint8))
    sha = {s: vc.vs.sha(tmp_path / 'root' / f'{s}.npz') for s in 'abvt'}
    work = tmp_path / 'work'
    work.mkdir()
    (work / 'order.json').write_text(json.dumps({'train': [['root', s, sha[s]] for s in 'ab'], 'val': [['root', 'v', sha['v']]],
                                                 'test': [['root', 't', sha['t']]]}))
    std = tmp_path / 'std.npz'
    np.savez(std, mean=np.zeros(e.WIDTH, np.float32), sd=np.ones(e.WIDTH, np.float32))
    script = str(Path(vc.__file__))

    def go(mode, *more, ok=True):
        done = subprocess.run([sys.executable, script, mode, '--dir', str(work), '--runs', str(tmp_path), '--standardization',
                               str(std), '--device', 'cpu', '--workers', '1', '--min-free-gb', '0', '--val-rows', '200', *more],
                              capture_output=True, text=True)
        assert (done.returncode == 0) == ok, done.stdout + done.stderr
        return done.stdout
    for name, nets in (('a', ['S:0.001', 'M:0.001', 'L:0.001']), ('c', ['C:0.001', 'B:0.001'])):
        go('train', '--name', name, '--rows', '4096', '--group', '1', '--nets', *nets)
        go('score', '--name', name)
    go('contested')
    out = json.loads(go('compare', '--name', 'c', '--against', 'a'))
    assert set(out['bar']) >= {'value 1: at least 0.0020 overall', 'value 2: beats M', 'policy 2: at least 0.0015 on contested'}
    assert {'C over S', 'B over S', 'C over M', 'B over C'} <= set(out)
    z = dict(np.load(work / 'contested.npz'))
    np.savez(work / 'contested.npz', **{**z, 'rows': 'other'})
    go('compare', '--name', 'c', '--against', 'a', ok=False)
