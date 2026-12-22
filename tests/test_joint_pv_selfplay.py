"""One round of policy self-play (scripts/joint_pv_selfplay.py): tables, rows, digests, and training on from a policy."""
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import joint_pv as jp  # noqa: E402
import joint_pv_policy as policy  # noqa: E402
import joint_pv_selfplay as sp  # noqa: E402

PLAN = json.loads((ROOT / 'experiments/jpv4-selfplay-data.json').read_text())
W = PLAN['learner']['stem']
have_weights = pytest.mark.skipif(not (ROOT / f'{W}.npz').exists(), reason='needs the local policy export')


def test_tables_follow_the_seed_and_past_policies_get_every_seat():
    past = [p['stem'] for p in PLAN['past']]
    first = PLAN['split']['train'][0]
    tables = [sp.table_of(s, past) for s in range(first, first + 1200)]
    assert tables == [sp.table_of(s, past) for s in range(first, first + 1200)]
    assert sum(k == 0 for k, _ in tables) == 600
    assert all(seats.count(None) == (4 if k == 0 else 2) for k, seats in tables)
    for s in range(4):
        assert sum(k == 1 and seats[s] is None for k, seats in tables) == 300
        assert {seats[s] for k, seats in tables if k == 1} == {None, *past}


def test_no_goodsettler_and_no_games_without_approval(tmp_path):
    assert not any('goodsettler' in json.dumps(PLAN[k]).lower() for k in ('learner', 'past', 'split'))
    assert PLAN['status'] != 'ready'
    with pytest.raises(SystemExit, match='Jerry'):
        sp.main([str(ROOT / 'experiments/jpv4-selfplay-data.json'), '--split', 'held', '--out', str(tmp_path / 'x')])
    assert not (tmp_path / 'x').exists()


@have_weights
def test_other_weights_are_refused():
    assert sp.pinned(PLAN['learner']) == W
    with pytest.raises(ValueError, match='declared weights'):
        sp.pinned({**PLAN['learner'], 'npz_sha256': '0' * 64})


@have_weights
def test_the_learner_samples_its_policy_and_keeps_what_it_played():
    import random
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game = Game.new(list('abcd'), 7)
    view = Observation.from_game(game, game.current)
    bot = sp.Learner(W, random.Random(0), 1.0)
    picks = [bot.choose(view, game.current) for _ in range(400)]
    x, legal, label, played, seat, turn, phase = bot.rows[0]
    assert len(bot.rows) == 400 and seat == game.current and jp.PHASES[phase] == view.phase
    assert all(r[2] == r[3] == jp.action_index(a, seat) and r[2] in r[1] for r, a in zip(bot.rows, picks))
    p = np.exp(jp.log_softmax([float(jp.logits(jp.load(W), [x])[0][0, i]) for i in legal]))
    seen = np.array([sum(r[2] == i for r in bot.rows) for i in legal]) / 400
    assert np.abs(seen - p).max() < 5 * np.sqrt(.25 / 400)
    if p.max() < .9:
        assert (seen > 0).sum() > 1


@have_weights
def test_training_on_starts_exactly_at_the_policy(monkeypatch):
    served = jp._read(W)[2]['served']
    if not (ROOT / f'{served}.npz').exists():
        pytest.skip('needs the local value export')
    monkeypatch.chdir(ROOT)
    import joint_pv_heads as heads
    net = heads.make_arm(torch, 'H2', served)
    net.load_state_dict(policy.started(torch, W, 'H2', served))
    x = torch.rand(3, jp.V3_WIDTH + jp.EXTRA)
    with torch.inference_mode():
        assert torch.equal(net.eval()(x)[0], jp.load(W)(x)[0])
    with pytest.raises(ValueError, match='another shape'):
        policy.started(torch, W, 'W256', served)


def test_plain_copying_has_no_pull_on_sampled_moves_and_weights_do():
    """The reason the round needs no penalty for leaving W: its own samples, unweighted, hold it still."""
    import joint_pv_train as train
    torch.manual_seed(0)
    logits = torch.tensor([[0.3, -0.2, 1.1, 0.0]], dtype=torch.float64, requires_grad=True)
    label = torch.multinomial(logits.detach().softmax(-1)[0], 200_000, replacement=True)
    for good, pull in ((1.0, 0.0), (2.0, None)):
        w = torch.where(label == 1, good, 1.0).double()
        grad, = torch.autograd.grad(train.policy_loss(torch, logits.expand(len(label), -1), label, w), logits)
        assert grad.abs().max() < 5e-3 if pull == 0.0 else grad[0, 1] < -.05


def test_the_screen_is_powered_and_separate(monkeypatch):
    import joint_pv_declare as declare
    monkeypatch.setitem(declare.STEMS, 'R1', declare.STEMS['W256'])
    monkeypatch.setattr(declare, 'pin', lambda stem: {'stem': stem})
    config = declare.selfplay()
    assert config['power']['joint_pass_probability'] >= .8 and config['gates'][0]['min_point'] == .007
    spans = [(a, a + n) for a, n in PLAN['split'].values()] + [
        (first, first + 4 * n + 8) for first, n in declare.BLOCKS.values()]
    new = spans[:2] + [(28340000, 28340000 + 4 * 8192 + 8)]
    assert all(b <= c or d <= a for a, b in new for c, d in spans if (a, b) != (c, d))




@pytest.fixture
def a_round(tmp_path, monkeypatch):
    """A finished round over made-up rows: real receipts, seals and training log, no games and no network."""
    import joint_pv_extract as extract
    monkeypatch.setattr(sp, 'pinned', lambda entry: entry['stem'])
    monkeypatch.setattr(policy.jp, 'artifact_sha256', lambda stem: f'sha of {stem}')
    monkeypatch.setattr(extract, 'CHUNK', 5)
    config = {'name': 'made-up', 'status': 'ready', 'temperature': 1.0, 'past': [],
              'learner': {'stem': 'W', 'npz_sha256': 'x'}, 'split': {'train': [100, 10], 'held': [200, 5]}}
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(config))
    np.savez(tmp_path / 'served.npz', a=np.zeros(1))

    def split(name):
        out, (first, count) = tmp_path / name, config['split'][name]
        extract.bind(out, sp.request(config, name))
        names = []
        for lo in range(first, first + count, 5):
            names.append(f'{name}-{lo}')
            np.savez(out / f'{names[-1]}.npz', game=np.repeat(np.arange(lo, lo + 5), 2))
            (out / f'{names[-1]}.json').write_text(json.dumps({
                **sp.request(config, name), 'source': {'replays.jsonl.gz': 'policy self-play'}, 'slice': [lo, lo + 5],
                'rows': 10, 'games': 5, 'errors': [], 'output_sha256': extract.file_sha256(out / f'{names[-1]}.npz')}))
        extract.finish(out, names)
        return [out / f'{n}.npz' for n in names]

    def train_on(files, run='run'):
        """What ``weigh``, ``group`` and ``train`` leave behind for these files."""
        run = tmp_path / run
        adv = run / 'adv'
        adv.mkdir(parents=True)
        digests = [json.loads(p.with_suffix('.json').read_text())['output_sha256'] for p in files]
        (adv / 'DONE.json').write_text(json.dumps({'parts': {p.stem: [d, 'adv'] for p, d in zip(files, digests)}}))
        (adv / 'GROUPS.json').write_text(json.dumps({
            'grouping': policy.GROUPS, 'done_sha256': policy.train_sha(adv / 'DONE.json'), 'table': {'1': [1, 0, 1, 1]}}))
        (run / 'net.pt').write_bytes(b'net')
        (run / 'log.json').write_text(json.dumps({
            'args': {'weights': str(adv), 'init': 'W'}, 'served': str(tmp_path / 'served'), 'arch': 'H2',
            'served_sha256': policy.train_sha(tmp_path / 'served.npz'), 'net_sha256': policy.train_sha(run / 'net.pt'),
            'declaration_sha256': policy.train_sha(plan), 'init_sha256': 'sha of W',
            'groups_sha256': policy.train_sha(adv / 'GROUPS.json'), 'data_sha256': policy.data_sha(digests)}))
        return run
    return config, plan, split('train'), split('held'), train_on


def test_training_and_held_out_games_cannot_be_swapped(a_round):
    config, plan, train_files, held_files, train_on = a_round
    run = train_on(train_files)
    assert policy.trained_round(np, run, plan, held_files)[1] == {1: [1, 0, 1, 1]}
    with pytest.raises(ValueError, match='not the declared held split'):
        policy.trained_round(np, run, plan, train_files)
    with pytest.raises(ValueError, match='a held-out part was trained on'):
        policy.trained_round(np, train_on(held_files, 'swapped'), plan, held_files)
    sp.declared(np, config, 'train', train_files)          # what ``train --init`` checks before it starts
    for files in (held_files, train_files[:1], [*train_files, held_files[0]], []):
        with pytest.raises(ValueError):
            sp.declared(np, config, 'train', files)


@pytest.mark.parametrize('split', ['train', 'held'])
def test_every_part_holds_every_game_of_its_seeds_and_no_other(a_round, split):
    config, _, train_files, held_files, _ = a_round
    files = {'train': train_files, 'held': held_files}[split]
    first = config['split'][split][0]
    sp.declared(np, config, split, files)
    for games in ([first] * 5, [first, first + 1, first + 3, first + 4], range(first, first + 6), range(first + 1, first + 6), []):
        np.savez(files[0], game=np.array(list(games), np.int64))
        with pytest.raises(ValueError, match='not exactly the seeds'):
            sp.declared(np, config, split, files)
    np.savez(files[0], game=np.arange(first, first + 5))
    sp.declared(np, config, split, files)
    receipt = files[0].with_suffix('.json')
    good = json.loads(receipt.read_text())
    for bad in ({'errors': ['7: ValueError: x']}, {'games': 4}):
        receipt.write_text(json.dumps({**good, **bad}))
        with pytest.raises(ValueError, match='failed games'):
            sp.declared(np, config, split, files)


def test_a_failed_game_stops_the_run_at_once(tmp_path, monkeypatch):
    import concurrent.futures
    monkeypatch.setattr(sp.concurrent.futures, 'ProcessPoolExecutor', lambda *_: concurrent.futures.ThreadPoolExecutor(1))
    monkeypatch.setattr(sp, 'pinned', lambda entry: entry['stem'])
    monkeypatch.setattr(sp.extract, 'CHUNK', 2)
    row = (np.zeros(jp.V3_WIDTH + jp.EXTRA), [0, 1], 0, 0, 0, 0, 0, 1)
    played = []

    def play(learner, past, temperature, seed):
        played.append(seed)
        if seed == 3:
            raise ValueError('made-up failure')
        return [row], 0, {}
    monkeypatch.setattr(sp, 'play', play)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({**PLAN, 'status': 'ready', 'split': {'train': [0, 8], 'held': [10, 2]}}))
    with pytest.raises(SystemExit, match='1 failed games, first 3'):
        sp.main([str(plan), '--split', 'train', '--out', str(tmp_path / 'out')])
    assert max(played) == 3 and not (tmp_path / 'out/DONE.json').exists()
    sp.main([str(plan), '--split', 'held', '--out', str(tmp_path / 'held')])
    sp.declared(np, json.loads(plan.read_text()), 'held', [tmp_path / 'held/held-10.npz'])


@pytest.mark.parametrize('field', ['net_sha256', 'declaration_sha256', 'init_sha256', 'served_sha256', 'groups_sha256',
                                   'data_sha256'])
def test_the_training_receipt_must_match_everything_it_names(a_round, field):
    _, plan, train_files, held_files, train_on = a_round
    run = train_on(train_files)
    log = json.loads((run / 'log.json').read_text())
    (run / 'log.json').write_text(json.dumps({**log, field: 'other'}))
    with pytest.raises(ValueError, match=field):
        policy.trained_round(np, run, plan, held_files)


def test_the_held_out_bound_is_not_rounded_before_it_decides():
    import joint_pv_heads as heads
    rows = {'game': np.arange(1000), 'w': np.full(1000, -4e-6)}
    low = heads.gap(np, rows, {'w': np.zeros(1000)}, 'w')[1]
    assert low < 0 and round(low, 5) == 0
