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
OPEN_PLAN = json.loads((ROOT / 'experiments/valtargets/c03o.json').read_text())   # c03o alone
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
    third = Root('third', {'train-0000': [0, 9]}, 'c')
    with pytest.raises(ValueError, match='holds its own games'):  # a sharer's rows cannot be shared on
        rs.check_disjoint_roots({'ends': ends, 'turns': turns, 'third': third}, {'turns': 'ends', 'third': 'turns'})
    with pytest.raises(ValueError, match='already shared with'):  # two sharers of one partner may not hold the same game,
        rs.check_disjoint_roots({'ends': ends, 'turns': turns, 'third': third}, {'turns': 'ends', 'third': 'ends'})
    opens = Root('opens', {'train-0001': [10, 19]}, 'c')          # but other games of it they may
    rs.check_disjoint_roots({'ends': ends, 'turns': turns, 'opens': opens}, {'turns': 'ends', 'opens': 'ends'})
    with pytest.raises(ValueError, match='count twice'):          # and none that the partner does not have
        rs.check_disjoint_roots({'ends': Root('ends', {'train-0000': [0, 9]}, 'a'), 'opens': Root('opens', {'train-0001': [5, 14]}, 'c'),
                                 'x': Root('x', {'train-0001': [5, 14]}, 'd')}, {'x': 'opens'} | {})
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


def test_the_nets_differ_only_in_their_rows():
    arms, old = PLAN['arms'], json.loads((ROOT / 'experiments/valtargets/c02v.json').read_text())
    assert PLAN['common'] == old['common'] and all(PLAN['roots'][r] == old['roots'][r] for r in old['roots'])
    ends = [*old['roots'], 'r22_500k']
    assert {a: spec['data'] for a, spec in arms.items()} == {
        'c03n': [*ends, 'r22_turns'], 'c03v': ends, 'c03m': ['r22_turns']}
    assert all(s['aux'] == old['arms']['c02v']['aux'] and s['init_from'] == 'init' for s in arms.values())
    assert [a for a, s in arms.items() if s.get('open_inputs')] == ['c03n', 'c03m']
    c03o, = OPEN_PLAN['arms'].values()                            # c03n and two more roots, nothing else
    assert c03o == {**arms['c03n'], 'purpose': c03o['purpose'], 'data': [*arms['c03n']['data'], 'r22_open', 'r20_spots'], 'weight': {'r20_spots': 4.0}}
    assert all(OPEN_PLAN[k] == PLAN[k] for k in ('init', 'common', 'selection', 'streaming', 'storage'))
    assert {k: v['pin'] if 'pin' in v else None for k, v in OPEN_PLAN['roots'].items() if k in ('r22_open', 'r20_spots')} == dict.fromkeys(
        ('r22_open', 'r20_spots'), {'done_sha256': 'pending'})     # on hold: its stage refuses
    assert {k: v for k, v in OPEN_PLAN['roots'].items() if k not in ('r22_open', 'r20_spots')} == PLAN['roots']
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


def test_the_candidate_seats_are_release_24_and_refused_until_their_nets_are_pinned():
    import random
    from scripts import lookahead as la, openhex_arena as oa, r20_closer_dc as cd, two_nets as tn
    from tools.openhex.arena import check_power
    screen = json.loads((ROOT / 'experiments/c03-one-net-gs.json').read_text())
    specs = {m['name']: m['candidate'] for m in screen['matchups']}
    assert {k: oa._look(v) for k, v in specs.items()} == {
        'gs-r24': 'R23', 'gs-one': 'C03_ONE', 'gs-pair': 'C03_PAIR'}
    assert set(tn.PAIRS) == set(cd.NET_ARMS) and {'C03_' + a for a in ('ONE', 'OPEN', 'ALONE', 'PAIR', 'NO_U158')} == set(la.CANDIDATES.values())
    assert {**la.CANDIDATES, 'make_r22_look_seat': 'C', 'make_r23_look_seat': 'R23',
            'make_r23_no_u158_look_seat': 'R23_NO_U158'} == oa.LOOK_FACTORIES
    assert all(callable(getattr(la, f)) for f in oa.LOOK_FACTORIES)
    for arm in ('C03_ONE', 'C03_OPEN', 'C03_ALONE', 'C03_NO_U158'):               # one net everywhere, judge of playouts included
        assert tn.PAIRS[arm][tn.PLAN] == tn.PAIRS[arm][tn.TURN] and la.judge_of(arm)[0] == tn.PAIRS[arm][tn.PLAN][0]
    assert la.judge_of('R23') == la.judge_of('C') == (la.STEM, la.JUDGE_SHA256) and cd.WITHOUT_P1 == ('C03_ALONE',)
    assert all(cd.SEAT_STEMS[a] == (tn.PAIRS[a][tn.PLAN][0],) and cd.ARMS[a] == cd.ARMS['C'] for a in cd.NET_ARMS)
    assert all(spec.endswith(':' + la.judge_of(oa._look(spec))[0]) for spec in specs.values())
    assert [(g['candidate'], g['control'], g['min_lcb']) for g in screen['gates']] == [
        ('gs-one', 'gs-r24', -.005), ('gs-pair', 'gs-r24', 0.0)]
    assert all(g['pass_probability'] >= .8 for g in check_power(screen)['gates'].values())
    if screen['status'] == 'pending-pins':
        for arm in la.CANDIDATES.values():
            with pytest.raises((FileNotFoundError, ValueError)):
                cd.make_closer_planner(tn.PAIRS[arm][tn.PLAN][0], random.Random(0), 'float64', arm)
        with pytest.raises(oa.AdmissionRefused):
            oa._swap_seat(specs['gs-one'])


def test_a_changed_test_shard_is_refused(tmp_path):
    np.savez(tmp_path / 'test-0000.npz', y=np.zeros(1))
    raw = hashlib.sha256((tmp_path / 'test-0000.npz').read_bytes()).hexdigest()
    (tmp_path / 'DONE.json').write_text(json.dumps({'shards': {'test-0000': raw, 'train-0000': 'not read'}}))
    assert [p.name for p in oc.shards(tmp_path)] == ['test-0000.npz']
    np.savez(tmp_path / 'test-0000.npz', y=np.ones(1))
    with pytest.raises(ValueError, match='differs from its seal'):
        list(oc.shards(tmp_path))


# ------------------------------------------------------------------------------------------------ openings
OPENINGS = json.loads((ROOT / 'experiments/opening-rows-r22-370k.json').read_text())


def test_the_openings_come_from_games_the_other_rows_left_out():
    stems = dict(tr.shard_list(OPENINGS))
    turns = {s for s, _ in tr.shard_list(ROWS) if s.startswith('train')}
    train = [s for s in stems if s.startswith('train')]
    first, n = BATCH['hosts']['ultra']['split']['train']
    assert len(train) == 370 and not turns & set(train) and len(stems) == 395
    assert max(b for s, (_, b) in stems.items() if s in train) == first + n - PLAN['common']['validation_games'] - 1
    root = OPEN_PLAN['roots']['r22_open']
    assert root['games_from'] == 'r22_500k' and root['declaration'] == 'opening-rows-r22-370k.json'


def test_the_trainer_and_the_producers_name_the_same_shards():
    playouts = json.loads((ROOT / 'experiments/opening-playouts-62k.json').read_text())
    for config in (ROWS, OPENINGS, playouts):
        named = {}
        for split in config['split']:
            named.update(rs.named_shards(config, split))
        assert named == dict(tr.shard_list(config))
    assert 'train-0100' in rs.named_shards(OPENINGS, 'train') and 'train-0000' in rs.named_shards(ROWS, 'train')


def test_a_net_replaces_p1_only_if_its_favourite_spots_win_as_often():
    rng = np.random.default_rng(0)
    game, chance = np.repeat(np.arange(500), 8), rng.uniform(0, .5, (4000, 16))
    won = rng.binomial(8, chance) / 8
    old = chance + rng.normal(0, .1, chance.shape)
    same, blind = oc.picks(np, old, old, won, game), oc.picks(np, rng.normal(size=chance.shape), old, won, game)
    assert same['pass'] and same['gain'] == [0, 0, 0] and not blind['pass'] and blind['gain'][0] < -.1
    edge = old.copy()                                             # one point worse on average is not good enough
    edge[:160] = -old[:160]
    assert -.02 < oc.picks(np, edge, old, won, game)['gain'][0] < -.005 and not oc.picks(np, edge, old, won, game)['pass']


def opened(tmp_path, monkeypatch, arm):
    """c02v's weights with the inputs opened that mark a moment: it plays, unmoved by the marks. As ``arm``'s one net."""
    from scripts import r20_closer_dc as cd, turn_phase as tp, two_nets as tn, value_swap_seat as seat
    from tiles_value_v3 import TilesValueNetV3
    phase, offer = tp.columns()
    marks = [*phase.values(), *range(offer.start, offer.stop)]
    with np.load(ROOT / 'checkpoints/value-c02v.npz') as z:
        w = {k: z[k] for k in z.files}
    x = w['parity_x'].copy()
    x[:, w['sd'] < 1e-3] = w['mean'][w['sd'] < 1e-3]
    w['parity_x'], w['parity_logit'] = x, TilesValueNetV3(str(ROOT / 'checkpoints/value-c02v'), dtype='float64').logits(x)
    glob, sd = w['w:glob.weight'].copy(), w['sd'].copy()
    glob[:, [int(np.flatnonzero(w['gidx'] == c)[0]) for c in marks]] = 0
    sd[marks] = 1
    w['w:glob.weight'], w['sd'] = glob, sd
    stem = str(tmp_path / 'opened')
    np.savez(f'{stem}.npz', **w)
    digest = hashlib.sha256(Path(f'{stem}.npz').read_bytes()).hexdigest()
    Path(f'{stem}.meta.json').write_text(json.dumps({'encoder': 'v3', 'npz_sha256': digest, 'pt_sha256': 'p', 'value_arm': 'opened'}))
    meta = hashlib.sha256(Path(f'{stem}.meta.json').read_bytes()).hexdigest()
    monkeypatch.setitem(seat.PINS_V3, stem, ('opened', digest, meta, 'p'))
    monkeypatch.setitem(tn.PAIRS, arm, dict.fromkeys((tn.PLAN, tn.TURN), (stem, digest, meta)))
    monkeypatch.setitem(cd.SEAT_STEMS, arm, (stem,))
    tn._turn_net.cache_clear()
    return stem


needs_nets = pytest.mark.skipif(not all((ROOT / 'checkpoints' / f).exists() for f in (
    'value-c02v.npz', 'value-c02m.npz', 'u158.npz', 'fastroll-1m.bin')) or not (ROOT / 'native/lookahead/build').exists(),
    reason='needs the local exports and the playout library')


@needs_nets
def test_the_seat_without_p1_never_opens_it_and_asks_only_what_the_openings_taught(tmp_path, monkeypatch):
    """A whole game of the seat ``C03_ALONE`` at every seat. P1's file is never read. In the setup the net is asked exactly the
    rows ``opening_rows`` makes from such a setup, among the other options; later the marks are those of the two nets."""
    import random
    import opening_rows as op
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import lookahead as la, net_placement as np1, turn_phase as tp
    from tiles_value_v3 import TilesValueNetV3
    stem = opened(tmp_path, monkeypatch, 'C03_ALONE')
    opened_files, read = [], Path.read_bytes
    monkeypatch.setattr(Path, 'read_bytes', lambda self: opened_files.append(str(self)) or read(self))
    phase, _ = tp.columns()
    asked, real = [], TilesValueNetV3.logits

    def spy(self, rows):
        asked.append(np.asarray(rows, np.float32))
        return real(self, rows)
    game = Game.new([f'value-swap-{i}' for i in range(4)], 28499200)
    bots = [la.make_look_planner(stem, random.Random(i), 'float64', arm='C03_ALONE') for i in range(4)]
    assert opened_files and not any('va_p1' in f for f in opened_files)
    monkeypatch.setattr(TilesValueNetV3, 'logits', spy)
    marks = lambda: {tuple(p for p, c in phase.items() if r[c]) for x in asked for r in x}  # noqa: E731
    setter = op.Setter()
    while game.phase.startswith('setup'):
        seat, view = game.current, Observation.for_policy(game, game.current, bots[game.current])
        asked.clear()
        action = bots[seat].choose(view, seat)
        assert action in view.legal_actions(seat) and marks() <= {tp.OPEN, tp.WAIT, tp.END} and tp.END in marks()
        setter.queue = [action]
        setter.choose(view, seat)
        row = setter.rows[-1][2].astype(np.float32)
        if view.phase == 'setup_settlement':                      # a road is not scored alone: its finished setup is
            assert any((x == row).all(1).any() for x in asked)
        game.apply(seat, action)
    assert any((x == setter.set_up()[seat][2].astype(np.float32)).all(1).any() for x in asked)
    assert [k for _, k, _ in setter.rows] == [0, 1] * 8 and all(b.net_placed == 4 and b.setup_net is None for b in bots)
    asked.clear()
    while game.winner is None and game.turn < 200:
        seat = game.current
        game.apply(seat, bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat))
    assert game.winner is not None and marks() == {tp.END, tp.ACT, tp.WAIT} and sum(b.look_stats['searched'] for b in bots)
    assert 'no P1' in bots[0].admission_identity()['placement'] and np1.KEEP == 16


@needs_nets
def test_placing_without_p1_reads_nothing_hidden(tmp_path, monkeypatch):
    """The deck shuffled and the opponents' cards replaced: the same choice at every setup decision."""
    import copy
    import random
    from catan_ai.engine import Game, Resource
    from catan_ai.observation import Observation
    from scripts import r20_closer_dc as cd
    bot = cd.make_closer_planner(opened(tmp_path, monkeypatch, 'C03_ALONE'), random.Random(1), 'float64', 'C03_ALONE')
    game, rng = Game.new(list('abcd'), 41), random.Random(5)
    while game.phase.startswith('setup'):
        seat, other = game.current, copy.deepcopy(game)
        rng.shuffle(other.deck)
        for s, p in enumerate(other.players):
            if s != seat:
                cards = [rng.choice(list(Resource)) for _ in range(sum(p.resources.values()))]
                p.resources = {r: cards.count(r) for r in Resource}
        action = bot.choose(Observation.for_policy(game, seat, bot), seat)
        assert bot.choose(Observation.for_policy(other, seat, bot), seat) == action
        game.apply(seat, action)


def test_the_setup_is_played_out_by_each_seats_own_best():
    """``finish`` against a plain loop, on a stand-in net whose scores depend on who asks and on the moment."""
    from contextlib import contextmanager
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from scripts import net_placement as npl

    class Net:
        seat = moment = None
        weights = np.random.default_rng(3).normal(size=1324)

        @contextmanager
        def seat_rows(self, seat):
            self.seat = seat
            yield self
            self.seat = None

        @contextmanager
        def asking(self, moments):
            self.moment, = set(moments.values())
            yield self
            self.moment = None

        def logits(self, rows):
            w = np.roll(self.weights, 7 * self.seat + 3 * len(self.moment))
            return np.asarray(rows)[:, :1324] @ w
    net = Net()
    start = Game.new(list('abcd'), 77)
    first = start.current
    games = []
    for action in start.legal_actions(first)[:5]:
        games.append(start.clone())
        games[-1].apply(first, action)
    plain = [g.clone() for g in games]
    npl.finish(net, games, encode_world)
    for g in plain:
        while g.phase in npl.SETUP:
            seat, legal = g.current, g.legal_actions(g.current)
            after = []
            for a in legal:
                after.append(g.clone())
                after[-1].apply(seat, a)
            moment = npl.OPEN if g.phase == 'setup_settlement' else npl.WAIT
            g.apply(seat, legal[npl.best(npl.values(net, [encode_world(x, seat) for x in after], seat, moment))])
    placed = lambda gs: [[(sorted(p.settlements), sorted(p.roads)) for p in g.players] for g in gs]  # noqa: E731
    assert placed(games) == placed(plain) and len({str(p) for p in placed(games)}) > 1


# ------------------------------------------------------------------------------------------------ opening spots played out
@needs_nets
def test_spots_are_played_from_the_exact_setup_with_the_same_luck():
    """Rebuilding a setup from its rows gives back its placements; the engine refuses what the rules refuse; the same seed gives
    the same games; and the seat that wins is counted, over all four seats once."""
    import random
    import opening_playouts as ops
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from scripts.value_placement import spot_row
    ops.build()
    player, rng = ops.Player(), random.Random(3)
    game, steps = Game.new(list('abcd'), 4242), []
    for index in range(8):
        seat = game.current
        legal = [a['vertex'] for a in game.legal_actions(seat)]
        spots = rng.sample(legal, 4)
        rows = [{'vertex': v, 'x': [round(float(q), 5) for q in spot_row(game, seat, v, encode_world)]} for v in spots]
        board, again = ops.older_choice({'seed': 4242}, {'seat': seat, 'setup_index': index, 'candidates': rows})
        played = player.play(game.board, steps, spots, 6, 11)
        assert (played == player.play(board, again, spots, 6, 11)).all() and played.shape == (4, 6) and set(played.ravel()) <= {0, 1}
        with pytest.raises(ValueError, match='illegal option'):
            player.play(game.board, steps, [next(v for v in range(54) if v not in legal)] if index else [54], 1, 0)
        game.apply(seat, {'type': 'build_settlement', 'vertex': spots[0]})
        roads = [tuple(a['edge']) for a in game.legal_actions(seat)]
        assert player.play(game.board, [*steps, spots[0]], roads, 3, 11).shape == (len(roads), 3)     # roads are options, too
        edge = roads[0]
        game.apply(seat, {'type': 'build_road', 'edge': edge})
        steps += [spots[0], tuple(edge)]
    with pytest.raises(ValueError, match='illegal placement'):
        player.play(game.board, steps, [0], 1, 0)                 # the setup is over
    start = [player.play(game.board, [], [v], 200, 5).mean() for v in (steps[0],)]
    assert 0 < start[0] < .7


def test_the_playouts_only_continue_games_of_our_own_seats(tmp_path, monkeypatch):
    import gzip
    import opening_playouts as ops
    root, out = tmp_path / 'batch', tmp_path / 'out'
    root.mkdir()
    out.mkdir()
    seats = {1: ['ours'] * 4, 2: ['ours', 'gs', 'gs', 'gs'], 3: ['ours', 'ours', 'gs', 'gs'], 4: ['ours'] * 4}
    for kind, line in (('games.jsonl.gz', lambda s: {'seats': seats[s]}), ('replays.jsonl.gz', lambda s: {'seed': s})):
        with gzip.open(root / f'train-0000.{kind}', 'wt') as f:
            f.writelines(json.dumps(line(s)) + '\n' for s in seats)
    (root / 'train-0000.npz').write_text('')
    (root / 'train-0000.json').write_text(json.dumps({'seeds': [1, 4], 'source_sha256': {}}))
    asked = []

    class Here:
        @staticmethod
        def map(_f, lines, chunksize):
            for line in lines:
                asked.append(json.loads(line)['seed'])
                yield asked[-1], {'x': np.zeros((2, 3)), 'y': np.zeros(2), 'target': np.array([.25, .5])}, None
    monkeypatch.setattr(ops, 'sources', lambda: 's')
    done = ops.one_shard(np, Here, {}, root, out, 'train-0000', [1, 4], {})
    assert asked == [1, 4] and done['choices'] == 2 and done['rows'] == 4


def test_the_pinned_playout_sources_are_not_part_of_the_new_entry(monkeypatch):
    from scripts import lookahead as la
    import opening_playouts as ops
    assert la.SOURCE not in ops.SOURCE.parents and la.sources() == la.SOURCES_SHA256
    monkeypatch.setattr(la, 'SOURCES_SHA256', 'another')
    with pytest.raises(ValueError, match='not the pinned'):
        ops.sources()


DUEL = ROOT / 'experiments/setup-lookahead-duel.json'


def test_the_duel_counts_wins_against_a_quarter_and_declares_its_seeds():
    import check_seed_blocks
    import opening_duel as od
    rule = json.loads(DUEL.read_text())
    assert any(name == DUEL.name and lo == rule['seeds'][0] for lo, _, name in check_seed_blocks.intervals(ROOT))
    game = lambda version, seed, place, won: {'version': version, 'seed': seed, 'place': place, 'won': won, 'changed': 2, 'setup_s': [.5]}  # noqa: E731
    rows = [game('alone', s, p, int(p == s % 4)) for s in range(400) for p in range(4)]                         # one in four
    rows += [game('combined', s, p, int(p == s % 4 or (p == 0 and s % 5 == 1))) for s in range(400) for p in range(4)]
    got = od.read(np, rows[::-1], rule)
    assert got['alone']['gain over 25%'] == 0 and not got['alone']['wins'] and got['labels hold up']
    assert abs(got['combined']['gain over 25%'] - .05 * .75) < 1e-12 and got['combined']['wins'] and got['combined']['setup choices changed'] == .5
    worse = [dict(r, won=r['won'] and r['seed'] % 9 > 0) if r['version'] == 'alone' else r for r in rows]
    assert not od.read(np, worse, rule)['labels hold up']


@pytest.fixture
def duel(tmp_path, monkeypatch):
    """(run(name, *arguments), what the pool was asked to play, write a timing with this mean)."""
    import opening_duel as od
    from scripts import lookahead as la, opening_playouts as ops
    asked = []

    class Here(Pool):
        def map(self, _f, jobs):
            asked.append(jobs)
            return []
    monkeypatch.setattr(od.concurrent.futures, 'ProcessPoolExecutor', Here)
    monkeypatch.setattr(ops, 'library', lambda: None)
    monkeypatch.setattr(la, 'check_release', lambda stem: None)
    first = json.loads(DUEL.read_text())['seeds'][0]

    def timing(seconds, seeds=range(first - 100, first - 86), places=4, version='combined', workers=28, budget=1000):
        path = tmp_path / 'timing.jsonl'
        path.write_text(''.join(json.dumps({'seed': s, 'place': p, 'version': version, 'budget': budget, 'workers': workers, 'seconds': seconds}) + '\n'
                                for s in seeds for p in range(places)))
        return str(path)
    return lambda name, *more: od.main(['--config', str(DUEL), '--out', str(tmp_path / name), *more]), asked, timing


def test_a_tiny_duel_cannot_touch_the_declared_seeds(duel, tmp_path):
    run, asked, _ = duel
    first = json.loads(DUEL.read_text())['seeds'][0]
    for more in (('--version', 'alone', '--tiny', '0'), ('--version', 'alone', '--tiny', '-1'), ('--version', 'alone', '--tiny', '101'),
                 ('--read', 'x', '--tiny', '101'), (), ('--version', 'other'), ('--version', 'alone', '--read', 'x'),
                 ('--version', 'alone'), ('--read', 'x'), ('--version', 'alone', '--tiny', '1', '--size', 'x')):
        with pytest.raises(SystemExit):
            run('bad', *more)
    assert not asked and not (tmp_path / 'bad').exists()
    run('one', '--version', 'alone', '--tiny', '1')
    run('most', '--version', 'alone', '--tiny', '100')
    assert [sorted({job[0] for job in jobs}) for jobs in asked] == [[first - 100], list(range(first - 100, first))]


def test_the_number_of_games_is_decided_unrounded_from_the_timing_and_binds_every_step(duel, tmp_path):
    """Codex's means: 46.51 and 46.54 s a game both read "6.0 hours", and 46.524 rounds to 46.52, below the cutoff of 46.523."""
    run, asked, timing = duel
    rule = json.loads(DUEL.read_text())
    first, size = rule['seeds'][0], str(tmp_path / 'size.json')
    assert rule['versions'] == {'alone': 1250, 'combined': 2000} and rule['seeds'][1] == 2000 and (rule['short'], rule['most_hours']) == (1250, 6)
    for seconds, seeds in ((46.51, (1250, 2000)), (46.54, (1250, 1250)), (46.524, (1250, 1250)), (46.523, (1250, 2000))):
        asked.clear()
        run('size.json', '--decide', timing(seconds), *(('--workers', '1') if seconds == 46.523 else ()))     # the option decides nothing
        for version, n in zip(rule['versions'], seeds):
            run(f'{version} {seconds}', '--version', version, '--size', size)
            assert sorted(asked[-1]) == [(s, p, version, 1000) for s in range(first, first + n) for p in range(4)]
    timing(30.)                                                   # another timing under the same name
    for more in (('--version', 'alone'), ('--read', 'x')):
        with pytest.raises(ValueError, match='changed since'):
            run('late', *more, '--size', size)
    for wrong in ({'seeds': range(first, first + 14)}, {'version': 'alone'}, {'workers': 1}, {'budget': 200}, {'places': 3}, {'seeds': range(first - 100, first - 87)},
                  {'seeds': range(first - 100, first - 85)}, {'seeds': range(first - 99, first - 85)}, {'seeds': []}):
        with pytest.raises(ValueError, match='not the declared timing'):
            run('size.json', '--decide', timing(30., **wrong))


def test_a_game_is_timed_raw_and_keeps_its_workers(duel, tmp_path, monkeypatch):
    import opening_duel as od
    run, _, _ = duel

    class One(Pool):
        def map(self, f, jobs):
            return [{'seconds': 46.5241234}]
    monkeypatch.setattr(od.concurrent.futures, 'ProcessPoolExecutor', One)
    run('row', '--version', 'combined', '--tiny', '1', '--workers', '28')
    assert json.loads((tmp_path / 'row').read_text()) == {'seconds': 46.5241234, 'workers': 28}
    source = (ROOT / 'scripts/opening_duel.py').read_text()
    assert 'round(' not in source                                 # nothing here is rounded, so nothing decides on a rounded number


# ------------------------------------------------------------------------------------------------ look-ahead in the setup
def test_playouts_count_by_how_many_there_are_and_go_to_the_better_options():
    from types import SimpleNamespace
    from scripts import setup_lookahead as sl
    view_of = [.30, .28, .26, .24, .22, .20, .18]
    few = sl.scores(view_of, [1, 0, 0, 0, 2, 0, 0], [5] * 7, 'setup_settlement', 'combined')
    many = sl.scores(view_of, [200, 0, 0, 0, 400, 0, 0], [1000] * 7, 'setup_settlement', 'combined')
    assert max(range(7), key=few.__getitem__) == 0 and max(range(7), key=many.__getitem__) == 4        # few playouts hardly move it
    assert sl.scores(view_of, [1, 0, 0, 0, 2, 0, 0], [5] * 7, 'setup_settlement', 'alone') == [.2, 0, 0, 0, .4, 0, 0]
    asked = []

    class Fake:
        def play(self, _board, _placed, options, n, seed):
            asked.append((list(options), n, seed))
            return np.array([[o == 14] * n for o in options], np.uint8)
    view = SimpleNamespace(seat=1, phase='setup_settlement', board=SimpleNamespace(tiles=[]))
    for how in ('alone', 'combined'):
        asked.clear()
        k, wins, games = sl.look(Fake(), view, [], list(range(10, 17)), view_of, 210, how)
        assert k == 4 and [(len(o), n) for o, n, _ in asked] == [(7, 10), (4, 17), (3, 23)] and games[4] == 50 == wins[4]
        assert len({s for *_, s in asked}) == 3 and sum(games) <= 210 and asked[2][0][0] == 14


@needs_nets
def test_setup_lookahead_starts_from_release_24s_own_choice_and_reads_nothing_hidden():
    """Release 24's choice is always the first candidate and its state is kept; the history gives the placements; another deck and
    other hidden cards give the same decision; after the setup the seat is Release 24 move for move."""
    import copy
    import random
    from catan_ai.engine import Game, Resource
    from catan_ai.observation import Observation
    from scripts import lookahead as la, opening_playouts as ops, setup_lookahead as sl
    ops.build()
    make = lambda: (sl.make_planner(la.STEM, random.Random(1), 'float64', budget=30), la.make_look_planner(la.STEM, random.Random(1), 'float64', arm='R23'))  # noqa: E731
    new, old = make()
    game, rng, steps = Game.new(list('abcd'), 41), random.Random(5), []
    while game.phase.startswith('setup'):
        seat, other = game.current, copy.deepcopy(game)
        rng.shuffle(other.deck)
        for s, p in enumerate(other.players):
            if s != seat:
                cards = [rng.choice(list(Resource)) for _ in range(sum(p.resources.values()))]
                p.resources = {r: cards.count(r) for r in Resource}
        view = Observation.for_policy(game, seat, new)
        assert sl.placements(view) == steps
        action, served = new.choose(view, seat), old.choose(view, seat)
        assert sl.candidates(new, view, seat)[0][0] == served and new.rng.getstate() == old.rng.getstate()
        assert action in view.legal_actions(seat) and new.choose(Observation.for_policy(other, seat, new), seat) == action
        old.choose(view, seat)
        steps.append(sl.option(action))
        game.apply(seat, action)
    assert new.setup_stats == {'looked': 32, 'changed': new.setup_stats['changed']}
    view = Observation.for_policy(game, game.current, new)
    broken = copy.copy(view)
    object.__setattr__(broken, 'events', view.events[1:])
    with pytest.raises(ValueError, match='history'):
        sl.placements(broken)
    (new, old), moves = make(), 0
    while game.winner is None and moves < 150:
        view = Observation.for_policy(game, game.current, new)
        action = new.choose(view, game.current)
        assert action == old.choose(view, game.current)
        game.apply(game.current, action)
        moves += 1


def test_the_first_check_stops_at_its_own_95_percent_bound():
    """Codex's example: 228 games up by 1/8 and 272 down by 1/8. The 99% bound of the other limits would miss it."""
    import opening_playouts as ops
    gain = oc.interval(np, np.r_[np.full(228, .125), np.full(272, -.125)], np.arange(500))
    rule = ops.stop_rule(gain)
    assert gain[2] > 0 and rule['stop'] and abs(rule['one-sided 95% upper bound'] + .001831) < 2e-6
    assert not ops.stop_rule([.0, -.01, .01])['stop']
