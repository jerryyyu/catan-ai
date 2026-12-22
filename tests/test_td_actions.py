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
             turn=np.array([t for t, _ in rows]), phase=np.array([p for _, p in rows]), lineup=np.zeros(6, np.int8),
             played=np.array([200, 1, 60, jp.REJECT, 1, jp.ACCEPT]))
    np.savez(tmp_path / 'p-0000.npz', game=np.full(3, 7), y=np.array([1, 0, 1]), seat=np.array([s for _, s in ends]),
             turn=np.array([t for t, _ in ends]), lineup=np.zeros(3, np.int8))
    e = np.zeros((3, jp.V3_WIDTH + jp.EXTRA), np.float16)
    e[:, 0] = [2, 8, 5]
    monkeypatch.setattr(td.train, 'load_value', lambda _np, _p: {'x': e, 'y': None, 'game': np.full(3, 7)})
    return td.chain(np, tmp_path / 'p-0000-00.npz', tmp_path / 'p-0000.npz')


def test_a_seats_positions_come_in_the_order_it_met_them(tmp_path, monkeypatch):
    d = made_up(tmp_path, monkeypatch)
    ours = d['seat'] == 1                                      # the refusal gives one more row, waiting without the offer
    assert d['x'][ours, 0].tolist() == [0, 1, 2, 3, 3, 4, 5, 6]     # and no setup row
    assert d['phase'][ours].tolist() == [ACT, ACT, td.END, REPLY, td.WAIT, ACT, td.END, REPLY]
    assert d['x'][~ours, 0].tolist() == [8] and d['phase'][~ours].tolist() == [td.END]   # others: ends of turns only
    assert (d['win'] == ours).all()


def test_the_moments_are_told_apart(tmp_path, monkeypatch):
    """The end of a turn, a turn in progress and waiting are three different inputs; the end is exactly the served one."""
    import turn_phase as tp
    d = made_up(tmp_path, monkeypatch)
    phase, offer = tp.columns()
    code = {k: tuple(p for p, c in phase.items() if d['x'][d['phase'] == k][0, c]) for k in (ACT, td.WAIT)}
    assert code == {ACT: tp.ACT, td.WAIT: tp.WAIT} and not d['x'][d['phase'] == td.WAIT][:, offer].any()
    assert len({tp.END, tp.ACT, tp.WAIT, tp.ROBBER, *((p,) for p in jp.PHASES)}) == len(jp.PHASES) + 2
    x = np.ones((2, jp.V3_WIDTH))
    before = x.copy()
    tp.pose(x, tp.ROBBER)
    moved = np.flatnonzero((x != before).any(0))
    assert set(moved) <= {*phase.values(), *range(offer.start, offer.stop)}


def test_ends_of_turns_carry_their_share():
    end = np.array([True] * 2 + [False] * 8)
    w = td.shares(np, end)
    assert np.isclose(w.mean(), 1) and np.isclose(w[end].sum(), td.END_SHARE * 10)
    assert (td.shares(np, np.ones(4, bool)) == 1).all()


def test_targets_run_from_the_next_position_to_the_result(tmp_path, monkeypatch):
    d = made_up(tmp_path, monkeypatch)
    d = {k: v[(d['seat'] == 1) & (d['phase'] != td.WAIT)] for k, v in d.items()}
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


def sealed_part(tmp_path, host, name='train-0000', games=(7,), part='train-0000-00', shard_games=None):
    """A producer root and a finished extraction of ``host``, sealed as the real ones; both hosts use the same names."""
    import json
    from joint_pv_extract import file_sha256
    root, folder = tmp_path / f'root-{host}', tmp_path / f'parts-{host}'
    root.mkdir(exist_ok=True)
    folder.mkdir()
    np.savez(root / f'{name}.npz', game=np.array(shard_games or games))
    (root / f'{name}.json').write_text(host)
    (root / 'DONE.json').write_text(json.dumps({'shard_files_sha256': {name: {
        'replays.jsonl.gz': f'replays of {host}', **{k: file_sha256(root / f'{name}.{k}') for k in ('npz', 'json')}}}}))
    np.savez(folder / f'{part}.npz', game=np.array(games))
    (folder / f'{part}.json').write_text(json.dumps({
        'source': {'replays.jsonl.gz': f'replays of {host}'}, 'slice': [0, len(games)], 'rows': len(games),
        'output_sha256': file_sha256(folder / f'{part}.npz')}))
    (folder / 'EXTRACT.json').write_text(host)
    (folder / 'DONE.json').write_text(json.dumps({'request_sha256': file_sha256(folder / 'EXTRACT.json'), 'parts': {
        part: file_sha256(folder / f'{part}.npz')}}))
    return folder, root


def test_parts_and_shards_of_two_hosts_cannot_be_mixed(tmp_path, monkeypatch):
    (mini, mini_root), (ultra, ultra_root) = (sealed_part(tmp_path, h, games=g) for h, g in (('mini', (7,)), ('ultra', (8,))))
    assert list(td.sources(mini, mini_root).values()) == [mini_root / 'train-0000.npz']
    for parts, root in ((mini, ultra_root), (ultra, mini_root)):
        with pytest.raises(ValueError, match='not made from'):
            td.sources(parts, root)
    np.savez(mini_root / 'train-0000.npz', game=np.array([8]))
    with pytest.raises(ValueError, match='differs from its seal'):
        td.sources(mini, mini_root)
    # and should a wrong shard ever get past the seals, the join itself refuses
    made_up(tmp_path, monkeypatch)
    monkeypatch.setattr(td.train, 'load_value', lambda _np, _p: {
        'x': np.zeros((3, jp.V3_WIDTH + jp.EXTRA), np.float16), 'game': np.full(3, 8)})
    with pytest.raises(ValueError, match='not in'):
        td.chain(np, tmp_path / 'p-0000-00.npz', tmp_path / 'p-0000.npz')


def test_trained_games_are_refused_under_any_name(tmp_path, monkeypatch):
    """The held-out check of a net trained on game 7, given game 7 again in a renamed part, and in an end-of-turn shard."""
    from types import SimpleNamespace
    run = tmp_path / 'run'
    run.mkdir()
    net = jp.make_net(torch)
    monkeypatch.setattr(td, 'pinned', lambda _served: 'c02v')
    torch.save({'served_sha256': 'c02v', 'net': net.state_dict(), 'varied': torch.zeros(jp.V3_WIDTH, dtype=torch.bool), 'games': torch.tensor([7])},
               run / 'net.pt')
    monkeypatch.setattr(jp, 'make_net', lambda *_: net)
    monkeypatch.setattr(td, 'values', lambda _t, _n, _net, x, _d: np.zeros(len(x)))
    row = lambda g: {'x': np.zeros((2, 1)), 'win': np.array([0, 1]), 'phase': np.array([ACT, td.END]),  # noqa: E731
                     'game': np.array(g), 'lineup': np.zeros(2)}
    monkeypatch.setattr(td, 'chain', lambda _np, part, _s: row(np.load(part)['game']))
    monkeypatch.setattr(td.train, 'load_value', lambda _np, p: {'x': np.zeros((2, 1)), 'y': np.array([0, 1]),
                                                               'game': np.load(p)['game']})
    args = lambda parts, root: SimpleNamespace(parts=parts, root=root, run=run, served='x', device='cpu',  # noqa: E731
                                               end_shards=['test-0000'])
    again, root = sealed_part(tmp_path, 'mini', games=(7, 7), part='test-renamed-00', name='test-renamed')
    with pytest.raises(ValueError, match='1 games were trained on'):
        td.check(args(again, root))
    fresh, root = sealed_part(tmp_path, 'ultra', games=(8, 9), part='test-0000-00', name='test-0000', shard_games=(9, 7))
    with pytest.raises(ValueError, match='test-0000.npz: 1 games were trained on'):   # the part is clean, the shard is not
        td.check(args(fresh, root))


def test_only_a_passing_net_is_exported(tmp_path, monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace
    monkeypatch.setattr(td, 'pinned', lambda _served: 'c02v')
    (tmp_path / 'net.pt').write_bytes(b'net')
    good = {'pass': True, 'net_sha256': hashlib.sha256(b'net').hexdigest(), 'served_sha256': 'c02v'}
    for wrong in ({'pass': False}, {'net_sha256': 'another net'}, {'served_sha256': 'another c02v'}):
        (tmp_path / 'check.json').write_text(json.dumps({**good, **wrong}))
        with pytest.raises(SystemExit, match='did not pass'):
            td.export(SimpleNamespace(run=tmp_path, served='c02v', unchecked=False))


def test_the_verdict_uses_unrounded_numbers():
    game, over = np.arange(22_000), 0.0003004
    ends = {'all': td.interval(np, np.full(len(game), over), game, td.SURE)}
    assert abs(ends['all'][2] - over) < 1e-12 and td.shown(ends)['all'][2] == 0.0003      # reads as the bar, fails it
    fine, better = {'all': [0, 0, td.END_BAR]}, [-1., -2., -1e-9]
    assert td.verdict(ends, better) == (False, True) and td.verdict(fine, better) == (True, True)
    assert td.verdict({**fine, 'GoodSettler tables': [0, 0, td.END_BAR + 1e-9]}, better)[0] is False
    for edge in (0., 1e-9):                                                           # reads as 0, is not below it
        assert td.verdict(fine, [-1., -2., edge]) == (True, False)


def test_only_the_pinned_served_net_is_used(tmp_path, monkeypatch):
    from scripts import value_swap_seat as seat
    monkeypatch.setattr(td, 'ROOT', tmp_path)
    monkeypatch.setattr(seat, 'ROOT', tmp_path)
    (tmp_path / 'checkpoints').mkdir()
    stem = tmp_path / 'checkpoints/value-c02v'
    Path(f'{stem}.npz').write_bytes(b'same shape, other weights')
    Path(f'{stem}.meta.json').write_text('{}')
    with pytest.raises(ValueError, match='hash mismatch'):
        td.pinned(stem)
    with pytest.raises(ValueError, match='not a pinned'):
        td.pinned(tmp_path / 'checkpoints/value-mine')
    if not (ROOT / 'checkpoints/value-c02v.npz').exists():
        return
    for f in ('npz', 'meta.json'):
        Path(f'{stem}.{f}').write_bytes((ROOT / f'checkpoints/value-c02v.{f}').read_bytes())
    assert td.pinned(stem) == seat.PINS_V3['checkpoints/value-c02v'][1]
