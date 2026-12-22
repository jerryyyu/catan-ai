"""TD targets on every position of a seat (scripts/td_actions.py)."""
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import joint_pv as jp  # noqa: E402
import td_actions as td  # noqa: E402

ACT, REPLY, SETUP = (jp.PHASES.index(p) for p in ('actions', 'trade_response', 'setup_road'))


def made_up(tmp_path, monkeypatch):
    """One game: seat 1 is ours. Its rows are numbered in ``x`` in the order they happened."""
    rows = [(0, SETUP), (1, ACT), (1, ACT), (3, REPLY), (5, ACT), (6, REPLY)]
    ends = [(1, 1), (2, 2), (5, 1)]          # (turn, seat); seat 2 is not ours
    x = np.zeros((len(rows), jp.V3_WIDTH + jp.EXTRA), np.float16)
    x[:, 0] = [9, 0, 1, 3, 4, 6]
    np.savez(tmp_path / 'p-0000-00.npz', x=x, win=np.ones(6, np.uint8), game=np.full(6, 7), seat=np.ones(6, np.int8),
             turn=np.array([t for t, _ in rows]), phase=np.array([p for _, p in rows]), lineup=np.zeros(6, np.int8))
    np.savez(tmp_path / 'p-0000.npz', y=np.array([1, 0, 1]), seat=np.array([s for _, s in ends]),
             turn=np.array([t for t, _ in ends]), lineup=np.zeros(3, np.int8))
    e = np.zeros((3, jp.V3_WIDTH + jp.EXTRA), np.float16)
    e[:, 0] = [2, 8, 5]
    monkeypatch.setattr(td.train, 'load_value', lambda _np, _p: {'x': e, 'y': None, 'game': np.full(3, 7)})
    return td.chain(np, tmp_path / 'p-0000-00.npz', tmp_path / 'p-0000.npz')


def test_a_seats_positions_come_in_the_order_it_met_them(tmp_path, monkeypatch):
    d = made_up(tmp_path, monkeypatch)
    assert d['x'][:, 0].tolist() == [0, 1, 2, 3, 4, 5, 6]     # no setup row, no other seat's row
    assert d['phase'].tolist() == [ACT, ACT, td.END, REPLY, ACT, td.END, REPLY]
    assert (d['seat'] == 1).all() and (d['win'] == 1).all()


def test_targets_run_from_the_next_position_to_the_result(tmp_path, monkeypatch):
    d = made_up(tmp_path, monkeypatch)
    value = np.array([.2, .3, .4, .5, .6, .7, .8])
    assert np.allclose(td.targets(np, d, value, 'result'), 1)
    monkeypatch.setattr(td, 'LAMBDA', 0.)
    assert np.allclose(td.targets(np, d, value, 'td'), [.3, .4, .5, .6, .7, .8, 1])
    monkeypatch.setattr(td, 'LAMBDA', 1.)
    assert np.allclose(td.targets(np, d, value, 'td'), 1)
    monkeypatch.setattr(td, 'LAMBDA', .5)
    out = td.targets(np, d, value, 'td')
    want = 1.
    for k in range(6, -1, -1):
        want = want if k == 6 else .5 * value[k + 1] + .5 * want
        assert abs(out[k] - want) < 1e-12
    assert ((out >= 0) & (out <= 1)).all()


def test_the_start_is_the_served_net_and_the_phase_can_be_learned():
    stem = ROOT / 'checkpoints/value-c02v'
    if not Path(f'{stem}.npz').exists():
        pytest.skip('needs the local value export')
    from encoding_v3 import token_index
    from tiles_value_v3 import TilesValueNetV3
    net = jp.make_net(torch, str(stem)).eval()
    with np.load(f'{stem}.npz') as z:
        dead, x = z['sd'] < 1e-3, z['parity_x'].astype(np.float32)
        x[:, dead] = z['mean'][dead]
    rows = torch.from_numpy(np.concatenate([x, np.zeros((len(x), jp.EXTRA), np.float32)], 1))
    served = TilesValueNetV3(str(stem)).logits(x)
    assert np.allclose(net.value(net.tokens(rows)).detach().numpy(), served, atol=1e-4)
    other = rows.clone()
    column = int(np.flatnonzero(dead)[-1])
    other[:, column] += 1
    assert torch.equal(net.value(net.tokens(other)), net.value(net.tokens(rows)))   # ignored at the start
    net.value(net.tokens(other)).sum().backward()
    where = [g for g in token_index()[2]].index(column)
    assert net.glob.weight.grad[:, where].abs().sum() > 0                            # and learnable
