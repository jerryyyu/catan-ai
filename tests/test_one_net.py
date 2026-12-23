"""One value net in place of two: the mid-turn rows, the trainer's additions, the offline limits, the candidate seats."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import one_net_check as oc  # noqa: E402
import row_stream as rs  # noqa: E402
import turn_rows as tr  # noqa: E402

PLAN = json.loads((ROOT / 'experiments/valtargets/c03.json').read_text())
ROWS = json.loads((ROOT / 'experiments/turn-rows-r22-100k.json').read_text())
BATCH = json.loads((ROOT / 'experiments/value-data-r22-500k.json').read_text())


# ------------------------------------------------------------------------------------------------ rows
def test_a_seats_chain_and_its_targets():
    rows = [(1, 'actions', 0), (1, 'actions', 0), (3, 'trade_response', 0), (3, 'waiting', 0), (5, 'robber', 0)]
    order, is_end = tr.chain(np, rows, {'turn': np.array([1, 5])})
    assert order.tolist() == [0, 1, 5, 2, 3, 4, 6] and is_end.tolist() == [False, False, True, False, False, False, True]
    v = np.array([.2, .3, .4, .5])
    assert np.allclose(tr.returns(np, v, 1, 1.), 1) and np.allclose(tr.returns(np, v, 1, 0.), [.3, .4, .5, 1])
    out = tr.returns(np, v, 0, .5)
    assert np.allclose(out, [.5 * .3 + .5 * out[1], .5 * .4 + .5 * out[2], .5 * .5, 0]) and ((out >= 0) & (out <= 1)).all()


def batch(tmp_path, seal=True):
    """A producer shard's four files, and the seal the batch writes at its end."""
    root = tmp_path / 'batch'
    root.mkdir(exist_ok=True)
    for kind in tr.INPUTS:
        (root / f'train-0000.{kind}').write_bytes(kind.encode())
    if seal:
        (root / 'DONE.json').write_text(json.dumps({'shard_files_sha256': {'train-0000': {
            k: tr.sha(root / f'train-0000.{k}') for k in tr.INPUTS}}}))
    return root


CONFIG = {'shard_games': 10, 'split': {'train': [100, 10]}, 'producer_split': {'train': 100}}


def made(tmp_path, root):
    out = tmp_path / 'rows'
    out.mkdir(exist_ok=True)
    np.savez(out / 'train-0000.npz', y=np.zeros(1))
    (out / 'train-0000.json').write_text(json.dumps({
        'seeds': [100, 109], 'npz_sha256': tr.sha(out / 'train-0000.npz'), 'code_sha256': {'a': 'b'}, 'made_by': {'values': {'nets': {}}},
        'inputs_sha256': {k: tr.sha(root / f'train-0000.{k}') for k in tr.INPUTS}}))
    return out


def test_rows_made_early_are_sealed_only_against_the_same_batch(tmp_path):
    from types import SimpleNamespace
    root = batch(tmp_path, seal=False)
    out = made(tmp_path, root)
    args = SimpleNamespace(root=root, out=out)
    with pytest.raises(FileNotFoundError):             # the batch is still running
        tr.seal(args, CONFIG)
    batch(tmp_path)
    tr.seal(args, CONFIG)
    assert json.loads((out / 'DONE.json').read_text())['shards'] == {'train-0000': tr.sha(out / 'train-0000.npz')}
    (root / 'train-0000.replays.jsonl.gz').write_bytes(b'replayed on resume, other bytes')
    done = json.loads((root / 'DONE.json').read_text())
    done['shard_files_sha256']['train-0000']['replays.jsonl.gz'] = tr.sha(root / 'train-0000.replays.jsonl.gz')
    (root / 'DONE.json').write_text(json.dumps(done))
    with pytest.raises(ValueError, match='replays'):
        tr.seal(args, CONFIG)


def test_a_shard_counts_once_the_batch_recorded_it_and_only_with_those_files(tmp_path):
    root = batch(tmp_path)
    assert not tr.finished(root, 'train-0000')          # all four files are there, but the batch may still delete them
    (root / 'ok').mkdir()
    good = {k: tr.sha(root / f'train-0000.{k}') for k in tr.INPUTS}
    (root / 'ok/train-0000.json').write_text(json.dumps({'sha256': {**good, 'games.jsonl.gz': 'another file'}}))
    assert tr.finished(root, 'train-0000')
    with pytest.raises(ValueError, match='games.jsonl.gz.*not the files the batch recorded'):
        tr.one_shard(np, None, CONFIG, root, tmp_path, 'train-0000', [100, 109])
    (root / 'ok/train-0000.json').write_text(json.dumps({'sha256': good}))
    with pytest.raises(json.JSONDecodeError):           # past the check: it goes on to read the made-up shard itself
        tr.one_shard(np, None, CONFIG, root, tmp_path, 'train-0000', [100, 109])


class Pool:
    """A process pool in this process, whose nets are said to run as they should."""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def submit(self, _f):
        from types import SimpleNamespace
        return SimpleNamespace(result=lambda: {'nets': {}})


def test_stop_ends_an_idle_follower(tmp_path, monkeypatch):
    """Nothing is finished and nothing will be: STOP must still be seen, before the first wait and after any other."""
    from types import SimpleNamespace
    monkeypatch.setattr(tr.concurrent.futures, 'ProcessPoolExecutor', Pool)
    out = tmp_path / 'rows'
    args = SimpleNamespace(root=tmp_path, out=out, shards=None, workers=1, follow=True)
    waits = []

    def wait(seconds):
        waits.append(seconds)
        assert len(waits) < 4, 'STOP was not looked at while waiting'
        if len(waits) == 2:
            (out / 'STOP').touch()
    monkeypatch.setattr(tr.time, 'sleep', wait)
    tr.extract(args, CONFIG)
    assert len(waits) == 2
    tr.extract(args, CONFIG)                                       # STOP is still there: it does not even start
    assert len(waits) == 2


def test_rows_are_made_only_by_the_screened_engines(monkeypatch):
    from types import SimpleNamespace
    net = lambda dtype, engine: SimpleNamespace(meta={'npz_sha256': 'x'}, dtype_name=dtype, _native_engine=engine)  # noqa: E731
    monkeypatch.setattr(tr, '_values', lambda: None)
    monkeypatch.setitem(tr._NETS, 'loaded', {'plan net': net('float32', 1), 'turn net': net('float32', 1)})
    assert {v['kernel'] for v in tr.engines()['nets'].values()} == {'accelerate'}
    for bad in (net('float64', 1), net('float32', None)):
        monkeypatch.setitem(tr._NETS, 'loaded', {'plan net': net('float32', 1), 'turn net': bad})
        with pytest.raises(ValueError, match='float32 Accelerate'):
            tr.engines()


def test_every_group_of_the_one_net_holds_positions_inside_turns():
    """The launcher uses the plan's window, and at that window no stretch of training goes without mid-turn rows."""
    from types import SimpleNamespace
    launcher = (ROOT / 'scripts/one_net_ultra.sh').read_text()
    window = PLAN['streaming']['buffer_rows']
    assert "['streaming']['buffer_rows']" in launcher and '--buffer-rows $window' in launcher and '1000000' not in launcher
    assert f'{window} rows' in PLAN['streaming']['rows'] or str(window) in PLAN['streaming']['loader']
    fit = lambda root, shards, rows: [SimpleNamespace(root=root, key=(0, f'train-{i:04d}'), fit=np.ones(rows, bool))  # noqa: E731
                                      for i in range(shards)]
    plans = [*fit('old', 1340, 1000), *fit('r22_500k', 470, 1000), *fit('r22_turns', 98, 1000)]
    rows = 91_000_000 + 32_000_000 + 57_000_000
    for size, empty in ((window, False), (1_000_000, True)):
        groups = rs.plan_epoch(plans, ['old', 'r22_500k', 'r22_turns'], -(-rows // size), 0, 0)
        assert any(all(p.root != 'r22_turns' for p in g) for g in groups) is empty


def test_the_declared_rows_are_whole_shards_of_the_batch_and_no_validation_game():
    stems = tr.shard_list(ROWS)
    split = BATCH['hosts']['ultra']['split']
    assert len(stems) == 110 and stems[0] == ('train-0000', [30000000, 30000999]) and stems[100] == ('test-0000', [30475000, 30475999])
    assert ROWS['producer_split'] == {k: v[0] for k, v in split.items()} and ROWS['shard_games'] == BATCH['shard_games']
    first, n = split['train']
    assert sum(ROWS['split']['train']) <= first + n - PLAN['common']['validation_games']


# ------------------------------------------------------------------------------------------------ roots that share games
class Root:
    def __init__(self, name, train, digest):
        self.name, self.dirs, self.split, self.blocks, self.digest = name, [Path(f'/{name}')], {'train': 0}, train, digest

    def inventory(self, split):
        return {(0, stem): seeds for stem, seeds in self.blocks.items()}

    def npz_sha(self, key):
        return f'{self.digest}{key[1]}'


def test_only_a_declared_sharer_may_hold_the_same_games():
    ends = Root('ends', {'train-0000': [0, 9], 'train-0001': [10, 19]}, 'a')
    turns = Root('turns', {'train-0000': [0, 9]}, 'b')
    with pytest.raises(ValueError, match='count twice'):
        rs.check_disjoint_roots({'ends': ends, 'turns': turns})
    rs.check_disjoint_roots({'ends': ends, 'turns': turns}, {'turns': 'ends'})
    with pytest.raises(ValueError, match='not the games of'):    # same stem, other games
        rs.check_disjoint_roots({'ends': ends, 'turns': Root('turns', {'train-0000': [30, 39]}, 'b')}, {'turns': 'ends'})
    with pytest.raises(ValueError, match='count twice'):         # a third root is not covered
        rs.check_disjoint_roots({'ends': ends, 'turns': turns, 'x': Root('x', {'train-0000': [5, 14]}, 'c')}, {'turns': 'ends'})
    third = Root('third', {'train-0000': [0, 9]}, 'c')           # two sharers of one partner, or a chain, are no pair
    for pairs in ({'turns': 'ends', 'third': 'ends'}, {'turns': 'ends', 'third': 'turns'}):
        with pytest.raises(ValueError, match='one root with one other'):
            rs.check_disjoint_roots({'ends': ends, 'turns': turns, 'third': third}, pairs)
    with pytest.raises(ValueError, match='count twice'):         # nor when the partner is absent
        rs.check_disjoint_roots({'turns': turns, 'x': Root('x', {'train-0000': [5, 14]}, 'c')}, {'turns': 'ends'})


# ------------------------------------------------------------------------------------------------ the trainer's additions
def test_opening_inputs_changes_no_value_the_net_knows():
    torch = pytest.importorskip('torch')
    import value_stream as vs
    from tiles_v3 import make_net_v3
    from encoding_v3 import WIDTH, XG0
    torch.manual_seed(0)
    net = make_net_v3(torch).eval()
    mean, sd = torch.zeros(WIDTH), torch.ones(WIDTH)
    never = [XG0 + 6, XG0 + 13, XG0 + 22]
    sd[never] = 1e-6
    sd[3] = 1e-6                                                  # a board input fixed by geometry: left alone
    x = torch.randn(4, WIDTH)
    x[:, never] = 0.
    x[:, 3] = 0.
    with torch.no_grad():
        before = net((x - mean) / sd)
        new_sd, opened = vs.open_inputs(torch, net, sd)
        assert opened.nonzero()[:, 0].tolist() == never and new_sd[3] == sd[3] and (new_sd[never] == 1).all()
        assert torch.equal(net((x - mean) / new_sd), before)
        x[:, never] = 1.
        assert torch.equal(net((x - mean) / new_sd), before)       # ignored at the start
    net((x - mean) / new_sd).sum().backward()
    where = [net.gidx.tolist().index(c) for c in never]
    assert (net.glob.weight.grad[:, where].abs().sum(0) > 0).all()  # and learnable


def test_a_root_with_targets_is_taught_them_and_others_the_result(monkeypatch):
    import value_stream as vs
    from types import SimpleNamespace
    plans = [SimpleNamespace(root=r, label=r, fit=np.array([True, False, True])) for r in ('ends', 'turns')]
    x = np.zeros((3, 4), np.float16)
    arrays = {'ends': {'x': x, 'y': np.array([1, 0, 0])},
              'turns': {'x': x, 'y': np.array([1, 0, 0]), 'target': np.array([.7, .9, .2], np.float32)}}
    monkeypatch.setattr(vs.rs, 'read_group', lambda _roots, group, *_: ((p, arrays[p.root]) for p in group))
    ask = lambda group: vs.fill_group(None, group, lambda a: a['x'], None, False, {'ends': 0, 'turns': 0},  # noqa: E731
                                      {'ends': 1., 'turns': 1.}, 1)[1]
    assert np.allclose(ask(plans), [1, 0, .7, .2])
    assert ask(plans[:1]).dtype == np.uint8                       # without such a root nothing changes
    arrays['turns']['target'][0] = 1.2
    with pytest.raises(ValueError, match='outside'):
        ask(plans)


def test_the_three_nets_differ_only_in_their_rows():
    arms, old = PLAN['arms'], json.loads((ROOT / 'experiments/valtargets/c02v.json').read_text())
    assert PLAN['common'] == old['common'] and all(PLAN['roots'][r] == old['roots'][r] for r in old['roots'])
    ends = [*old['roots'], 'r22_500k']
    assert {a: spec['data'] for a, spec in arms.items()} == {
        'c03n': [*ends, 'r22_turns'], 'c03v': ends, 'c03m': ['r22_turns']}
    assert all(s['aux'] == old['arms']['c02v']['aux'] and s['init_from'] == 'init' for s in arms.values())
    assert [a for a, s in arms.items() if s.get('open_inputs')] == ['c03n', 'c03m']
    if PLAN['status'] != 'ready':
        assert PLAN['roots']['r22_500k']['pin']['done_sha256'] == 'pending'


# ------------------------------------------------------------------------------------------------ limits and seats
def test_the_limits_are_decided_unrounded_at_both_tables():
    game, table = np.arange(4000), np.repeat([0, 1], 2000)
    judge = lambda a, b: oc.verdict(np, np.where(table == 1, b, a), game, table, oc.ENDS_LIMIT)  # noqa: E731
    assert judge(0., 0.)['pass'] and judge(-.001, .00059)['pass']
    assert not judge(-.001, .0006001)['pass'] and not judge(.0010, 0.)['pass']
    over = oc.interval(np, np.full(4000, .0003004), game)
    assert abs(over[2] - .0003004) < 1e-12
    noisy = np.where(game % 2 == 0, .02, -.02)
    assert not oc.verdict(np, noisy, game, table, oc.ENDS_LIMIT)['pass']      # an average of 0 is not enough


def test_the_candidate_seats_are_refused_until_their_nets_are_pinned():
    import random
    from scripts import openhex_arena as oa, r20_closer_dc as cd, two_nets as tn
    from tools.openhex.arena import check_power
    screen = json.loads((ROOT / 'experiments/c03-one-net-gs.json').read_text())
    arms = {m['name']: oa._closer_arm(m['candidate']) for m in screen['matchups']}
    assert arms == {'gs-r23': 'R23', 'gs-one': 'C03_ONE', 'gs-pair': 'C03_PAIR'} and set(tn.PAIRS) == set(cd.NET_ARMS)
    assert tn.PAIRS['C03_ONE'][tn.PLAN] == tn.PAIRS['C03_ONE'][tn.TURN]
    assert all(cd.SEAT_STEMS[a] == (tn.PAIRS[a][tn.PLAN][0],) and cd.ARMS[a] == cd.ARMS['C'] for a in cd.NET_ARMS)
    assert [(g['candidate'], g['control'], g['min_lcb']) for g in screen['gates']] == [
        ('gs-one', 'gs-r23', -.005), ('gs-pair', 'gs-r23', 0.0)]
    assert all(g['pass_probability'] >= .8 for g in check_power(screen)['gates'].values())
    if screen['status'] == 'pending-pins':
        for arm in ('C03_ONE', 'C03_PAIR'):
            with pytest.raises((FileNotFoundError, ValueError)):
                cd.make_closer_planner(tn.PAIRS[arm][tn.PLAN][0], random.Random(0), 'float64', arm)


def test_a_changed_test_shard_is_refused(tmp_path):
    np.savez(tmp_path / 'test-0000.npz', y=np.zeros(1))
    raw = hashlib.sha256((tmp_path / 'test-0000.npz').read_bytes()).hexdigest()
    (tmp_path / 'DONE.json').write_text(json.dumps({'shards': {'test-0000': raw, 'train-0000': 'not read'}}))
    assert [p.name for p in oc.shards(tmp_path)] == ['test-0000.npz']
    np.savez(tmp_path / 'test-0000.npz', y=np.ones(1))
    with pytest.raises(ValueError, match='differs from its seal'):
        list(oc.shards(tmp_path))
