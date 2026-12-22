"""Joint policy + value network: action space, hidden-information boundary, value export and seat legality."""
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import joint_pv as jp  # noqa: E402
from catan_ai.engine import RESOURCES, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402


def positions(seed, count=400, offers=False):
    """Observations of one randomly played game (engine legality), with the live game."""
    game, rng = Game.new(list('abcd'), seed), random.Random(seed)
    for _ in range(count):
        if game.winner is not None:
            return
        seat = game.current
        view = Observation.from_game(game, seat)
        yield game, view, seat
        acts = view.legal_actions(seat)
        busy = [a for a in acts if a['type'] != 'end_turn']
        action = rng.choice(busy if busy and rng.random() < .8 else acts)
        made = jp.options(view, seat)
        trades = [a for a in made.values() if a['type'] == 'offer_trade']
        if offers and trades and rng.random() < .3:
            action = rng.choice(trades)
        game.apply(seat, action)


def test_every_legal_action_has_its_own_index():
    seen = set()
    for seed in range(12):
        for _, view, seat in positions(seed, offers=True):
            index = [jp.action_index(a, seat) for a in view.actions]
            single = [a for a, i in zip(view.actions, index) if i is None]
            assert all(a.get('card') == 'year_of_plenty' and len(a['resources']) == 1 for a in single)
            index = [i for i in index if i is not None]
            assert len(set(index)) == len(index) and all(0 <= i < jp.N_ACTIONS for i in index)
            seen |= {view.phase}
    assert seen == set(jp.PHASES)


def test_offers_are_legal_capped_and_not_repeated():
    checked = 0
    for game, view, seat in positions(3, offers=True):
        offers = {i: a for i, a in jp.options(view, seat).items() if a['type'] == 'offer_trade'}
        for i, action in list(offers.items())[:5]:
            assert jp.action_index(action, seat) == i
            game.clone(copy_events=True).apply(seat, action)
            assert i not in jp.options(view, seat, [i - jp.OFFER])
            checked += 1
        assert not [i for i in jp.options(view, seat, range(jp.MAX_OFFERS)) if jp.OFFER <= i < jp.N_GLOBAL]
    assert checked


def scramble(game, seat, rng):
    """Redeal what ``seat`` cannot see: opponents' hands (same sizes) and hidden development cards."""
    other = [s for s in range(4) if s != seat]
    cards = [r for s in other for r, n in game.players[s].resources.items() for _ in range(n)]
    rng.shuffle(cards)
    dev = [c for s in other for c, _ in game.players[s].development] + list(game.deck)
    rng.shuffle(dev)
    for s in other:
        p = game.players[s]
        size = sum(p.resources.values())
        hand, cards = cards[:size], cards[size:]
        p.resources = {r: hand.count(r) for r in RESOURCES}
        p.development = [(dev.pop(), t) for _, t in p.development]
    game.deck = dev


def test_hidden_cards_cannot_reach_the_network():
    from joint_pv_seats import world_of
    rng, moved = random.Random(5), 0
    for seed in (1, 2, 4):
        for game, view, seat in positions(seed):
            other = game.clone(copy_events=True)
            scramble(other, seat, rng)
            moved += any(other.players[s].resources != game.players[s].resources for s in range(4))
            hidden = Observation.from_game(other, seat)
            assert hidden == view
            assert np.array_equal(jp.input_row(view, world_of(view)), jp.input_row(hidden, world_of(hidden)))
            assert list(jp.options(view, seat)) == list(jp.options(hidden, seat))
    assert moved > 100


def artifact(torch, folder, seed=0):
    """An exported joint net with random weights (the arena's artifact form)."""
    import hashlib
    import json
    torch.manual_seed(seed)
    stem = folder / 'joint-test'
    np.savez(f'{stem}.npz', **{k: v.numpy() for k, v in jp.make_net(torch).state_dict().items()})
    digest = hashlib.sha256(Path(f'{stem}.npz').read_bytes()).hexdigest()
    Path(f'{stem}.meta.json').write_text(json.dumps({'kind': jp.KIND, 'npz_sha256': digest, 'actions': jp.N_ACTIONS}))
    return str(stem)


def test_policy_seat_plays_whole_games_legally(tmp_path):
    torch = pytest.importorskip('torch')
    from joint_pv_seats import PolicyOnly
    stem = artifact(torch, tmp_path)
    game = Game.new(list('abcd'), 7)
    bots = [PolicyOnly(stem, random.Random(i), temperature=1.0) for i in range(4)]
    kinds = set()
    for _ in range(1500):
        if game.winner is not None:
            break
        seat = game.current
        action = bots[seat].choose(Observation.from_game(game, seat), seat)
        kinds.add(action['type'])
        game.apply(seat, action)   # the engine refuses an illegal move
    assert {'offer_trade', 'end_turn', 'build_road'} <= kinds


def test_an_artifact_whose_weights_differ_from_its_metadata_is_refused(tmp_path):
    torch = pytest.importorskip('torch')
    stem = artifact(torch, tmp_path)
    raw = bytearray(Path(f'{stem}.npz').read_bytes())
    raw[-1] ^= 1
    Path(f'{stem}.npz').write_bytes(raw)
    with pytest.raises(ValueError, match='differ'):
        jp.load(stem)


def test_arena_registers_only_the_two_joint_seats():
    from scripts import openhex_arena as cli
    base = 'plugin:scripts.joint_pv_seats:'
    assert cli._joint(base + 'make_policy_seat:checkpoints/joint-x') == 'policy'
    assert cli._swap_seat(base + 'make_search_seat:checkpoints/joint-x')[0] == 'checkpoints/joint-x'
    assert cli._joint('plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:checkpoints/value-c01vm') is None
    for bad in ('make_seat:checkpoints/joint-x', 'make_search_seat:checkpoints/value-c01vm', 'make_policy_seat:'):
        with pytest.raises(cli.AdmissionRefused):
            cli._swap_seat(base + bad)


def test_value_half_exports_to_the_serving_net():
    torch = pytest.importorskip('torch')
    from tiles_value_v3 import TilesValueNetV3
    torch.manual_seed(1)
    net = jp.make_net(torch).eval()
    for p in (net.pos, net.kind):
        torch.nn.init.normal_(p, std=.02)
    rows = []
    from joint_pv_seats import world_of
    for _, view, _seat in positions(9, 60):
        rows.append(jp.input_row(view, world_of(view)))
    rows = np.stack(rows)
    rows[:, jp.V3_WIDTH:] = 0
    served = TilesValueNetV3.from_arrays(*jp.value_arrays(net), dtype='float64')
    assert np.allclose(jp.logits(net, rows)[1], served.logits(rows[:, :jp.V3_WIDTH]), atol=1e-5)


def test_a_vertex_logit_sums_its_tiles():
    torch = pytest.importorskip('torch')
    net = jp.make_net(torch)
    assert np.bincount(net.corner.numpy(), minlength=54).tolist() == [
        sum(v in t.vertices for t in Game.new(list('abcd'), 0).board.tiles) for v in range(54)]
    assert np.bincount(net.side.numpy(), minlength=72).sum() == 114


def test_teacher_steps_drop_nothing():
    """A recorded discard becomes one engine step per card, in the engine's resource names."""
    from joint_pv_extract import engine_steps
    steps = engine_steps({'type': 'discardResources', 'resources': {'wood': 2, 'ore': 1}}, None, None)
    assert [s['resource'] for s in steps] == ['lumber', 'lumber', 'ore']


def test_scoring_beam_steps_does_not_change_the_root_prior(monkeypatch):
    """Root, then a step without offers, then the same root again: the root's log probabilities must not move."""
    from types import SimpleNamespace

    import joint_pv_seats as seats
    acting = [v for seed in range(6) for _, v, _s in positions(seed) if v.phase == 'actions']
    root = next(v for v in acting if len(v.actions) > 1 and jp.legal_offers(v, v.seat))
    child = next(v for v in acting if not jp.legal_offers(v, v.seat))
    logits = np.linspace(-2, 3, jp.N_ACTIONS)
    monkeypatch.setattr(jp, 'logits', lambda net, rows: (np.stack([logits]), None))
    monkeypatch.setattr(jp, 'input_row', lambda view, world, made: None)
    bot = SimpleNamespace(tokens=None, joint_net=None, _joint_world=lambda view: None)
    first = seats.JointPriorMixin.scores(bot, root, root.actions, True)
    assert min(first) < 0   # a real choice, so a lost offer list would move it
    seats.JointPriorMixin.scores(bot, child, child.actions, False)
    assert seats.JointPriorMixin.scores(bot, root, root.actions, True) == first


def test_a_failed_loader_fails_the_training_run(tmp_path):
    import queue
    import threading

    import joint_pv_train as train
    q = queue.Queue(2)
    missing = tmp_path / 'gone.npz'
    threading.Thread(target=train.produce, daemon=True, args=(
        np, [missing], [0], [8, 2], {str(missing): 0}, [], {}, 0,
        lambda path: train.load_part(np, path, .02), 3, 0, q, threading.Event())).start()
    with pytest.raises(RuntimeError, match='loader failed'):
        next(train.batches(q))


def fake_data(folder, games=6, rows=40):
    """Tiny decision parts and producer value shards with the fields the trainer reads."""
    import json

    import joint_pv_extract as extract
    rng = np.random.default_rng(0)
    data, root = folder / 'data', folder / 'root'
    data.mkdir()
    root.mkdir()
    n = games * rows
    for name in ('train-0000-00', 'train-0001-00', 'test-0000-00'):
        legal = np.zeros((n, jp.N_ACTIONS), bool)
        legal[:, :5] = True
        np.savez(data / f'{name}.npz', x=rng.random((n, jp.V3_WIDTH + jp.EXTRA)).astype(np.float16),
                 legal=np.packbits(legal, 1), label=rng.integers(0, 5, n).astype(np.int16),
                 win=rng.integers(0, 2, n).astype(np.uint8), phase=np.full(n, 3, np.int8),
                 game=np.repeat(np.arange(games), rows), seat=np.zeros(n, np.int8), played=np.zeros(n, np.int16),
                 lineup=np.zeros(n, np.int8), turn=np.full(n, 12, np.int16))
        (data / f'{name}.json').write_text(json.dumps({
            'rows': n, 'source': {'replays.jsonl.gz': name}, 'slice': [0, games],
            'output_sha256': extract.file_sha256(data / f'{name}.npz')}))
    (data / 'EXTRACT.json').write_text('{}')
    extract.finish(data, extract.folder_parts(data))
    for name in ('train-0000', 'train-0001', 'test-0000'):
        np.savez(root / f'{name}.npz', x=np.zeros((n, 1324), np.float16), ctx=np.zeros((n, 19), np.uint8),
                 y=rng.integers(0, 2, n).astype(np.uint8), game=np.repeat(np.arange(games), rows).astype(np.int32),
                 final_vp=rng.integers(2, 11, (n, 4)).astype(np.uint8), rank=rng.integers(1, 5, n).astype(np.uint8))
        (root / f'{name}.json').write_text(json.dumps({'rows': n}))
    return data, root


@pytest.mark.parametrize('decisions, ends', [([9], [2]), ([9], [5]), ([7, 1, 30], [100, 3, 41]), ([5, 5], [0, 1])])
def test_every_row_is_streamed_exactly_once(decisions, ends, monkeypatch):
    """Codex's cases (9 decisions with 2 and 5 value rows) and uneven ones, over two epochs."""
    import queue
    import threading

    import joint_pv_train as train
    def load(path):
        return {k: np.arange(decisions[path]) for k in ('x', 'legal', 'label', 'win', 'valued', 'weight')}
    monkeypatch.setattr(train, 'load_value', lambda _np, name: {'y': np.arange(ends[int(name[1:])])})
    files, values = list(range(len(decisions))), [f'v{i}' for i in range(len(ends))]
    used = train.Ledger(np, values, ends)
    for epoch in range(2):
        order, sizes = train.plan(np, decisions, 2, 4, epoch)
        ledger, mine, q = train.Ledger(np, files, decisions), slice(epoch, None, 2), queue.Queue()
        train.produce(np, files, order, sizes, ledger.start, values[mine], used.start, sum(ends[mine]), load, 2, epoch, q,
                      threading.Event())
        got = list(train.batches(q))
        assert len(got) == len(sizes) and max(len(d['label']) for d, _ in got) <= 4
        for d, v in got:
            ledger.mark(d['at'])
            if v:
                used.mark(v['at'])
        assert sum(ledger.check('decisions').values()) == sum(decisions)
    assert used.check('values') == dict(zip(values, ends))


def test_the_ledger_refuses_a_repeat_and_a_gap():
    import joint_pv_train as train
    for at, message in (([0, 1, 1, 2], '1 used more than once'), ([0, 2], '1 rows unused')):
        ledger = train.Ledger(np, ['a'], [3])
        ledger.mark(np.array(at))
        with pytest.raises(RuntimeError, match=message):
            ledger.check('rows of')


def test_training_refuses_a_receipt_of_another_part_or_none(tmp_path):
    import joint_pv_train as train
    data, _ = fake_data(tmp_path)
    parts = sorted(data.glob('*.npz'))
    assert list(train.inventory([data]).values()) == [240] * 3
    receipt = parts[0].with_suffix('.json')
    receipt.write_text(parts[1].with_suffix('.json').read_text())
    with pytest.raises(ValueError, match='does not describe'):
        train.inventory([data])
    receipt.unlink()
    with pytest.raises(ValueError, match='no extraction receipt'):
        train.inventory([data])


def extracted(folder, slices, digest='replays', name='train-0000'):
    """A finished extraction folder of ``slices`` of one replay file, through ``part`` and ``finish``."""
    from types import SimpleNamespace

    import joint_pv_extract as extract
    pool = SimpleNamespace(map=lambda f, jobs, chunksize: ({'data': {'label': np.arange(1)}, 'counts': {}, 'seconds': 0.}
                                                           for _ in jobs))
    extract.bind(folder, {'slices': slices})
    names = [f'{name}-{i:02d}' for i in range(len(slices))]
    for part, (lo, hi) in zip(names, slices):
        extract.part(pool, folder, part, range(hi - lo),
                     {'source': {'replays.jsonl.gz': digest, 'games.jsonl.gz': 'g'}, 'slice': [lo, hi]})
    extract.finish(folder, names)
    return folder


@pytest.mark.parametrize('name', ['train-0000', 'test-0000'])
def test_overlapping_games_are_refused_across_folders_and_splits(tmp_path, name):
    import joint_pv_train as train
    full = extracted(tmp_path / 'full', [[0, 250], [250, 500]])
    assert list(train.inventory([full]).values()) == [250, 250]
    after = extracted(tmp_path / 'after', [[500, 600]], name=name)
    other = extracted(tmp_path / 'other', [[0, 100]], digest='another file', name=name)
    assert sum(train.inventory([full, after, other]).values()) == 700   # touching slices and other files pass
    for i, clash in enumerate(([0, 100], [249, 251], [100, 700])):
        with pytest.raises(ValueError, match='same games'):
            train.inventory([full, extracted(tmp_path / f'clash{i}', [clash], name=name)])


def test_a_smaller_request_cannot_leave_parts_behind(tmp_path):
    """Codex's case: 500 games, then 250 in the same folder. Nothing is deleted, and the trainer never sees it."""
    import joint_pv_extract as extract
    import joint_pv_train as train
    root = tmp_path / 'root'
    root.mkdir()
    (root / 'DONE.json').write_text('{}')
    full = extract.settings(root, True, ['train-0000', 'train-0001'], 500)
    out = tmp_path / 'out'
    extract.bind(out, full)
    for shards, games, differ in ((['train-0000', 'train-0001'], 250, 'request_games'), (['train-0000'], 500, 'shards')):
        with pytest.raises(ValueError, match=f"different .'{differ}'"):
            extract.bind(out, extract.settings(root, True, shards, games))
    folder = extracted(tmp_path / 'folder', [[0, 250], [250, 500]])
    with pytest.raises(ValueError, match='train-0000-01'):   # a request that made only the first part
        extract.finish(folder, ['train-0000-00'])
    assert extract.folder_parts(folder) == ['train-0000-00', 'train-0000-01']
    (folder / 'train-0000-02.npz').write_bytes(b'')
    with pytest.raises(ValueError, match='not exactly'):
        train.inventory([folder])
    (folder / 'DONE.json').unlink()
    with pytest.raises(ValueError, match='not finished'):
        train.inventory([folder])


def test_extraction_resume_reuses_only_its_own_part(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import joint_pv_extract as extract
    made = []

    def work(job):
        made.append(job)
        return {'data': {'label': np.arange(3)}, 'counts': {}, 'seconds': 0.}
    monkeypatch.setattr(extract, '_work', work)
    pool = SimpleNamespace(map=lambda f, jobs, chunksize: map(f, jobs))
    want = {'relabel': True, 'source': {'replays.jsonl.gz': 'a', 'games.jsonl.gz': 'b'}, 'slice': [0, 2]}
    path = tmp_path / 'train-0000-00.npz'

    def run(**changes):
        extract.part(pool, tmp_path, 'train-0000-00', [1, 2], {**want, **changes})
    run()
    run()
    assert made == [1, 2]   # the second call reused the part
    for changes in ({'source': {'replays.jsonl.gz': 'other', 'games.jsonl.gz': 'b'}},
                    {'source': {'replays.jsonl.gz': 'a', 'games.jsonl.gz': 'other'}}, {'relabel': False},
                    {'slice': [2, 4]}):
        with pytest.raises(ValueError, match='made from different'):
            run(**changes)
    receipt = path.with_suffix('.json')
    text = receipt.read_text()
    receipt.unlink()
    with pytest.raises(ValueError, match='without its receipt'):
        run()
    receipt.write_text(text)
    np.savez(path, label=np.arange(4))
    with pytest.raises(ValueError, match='bytes differ'):
        run()
    assert made == [1, 2] and json.loads(text)['rows'] == 6


def test_an_output_folder_belongs_to_one_root(tmp_path):
    import joint_pv_extract as extract
    out = tmp_path / 'out'
    extract.bind(out, {'root': 'ultra', 'relabel': True})
    extract.bind(out, {'root': 'ultra', 'relabel': True})
    with pytest.raises(ValueError, match="different \\['root'\\]"):
        extract.bind(out, {'root': 'mini', 'relabel': True})
    old = tmp_path / 'old'
    old.mkdir()
    (old / 'train-0000-00.npz').write_bytes(b'')
    with pytest.raises(ValueError, match='no EXTRACT.json'):
        extract.bind(old, {'root': 'ultra'})


def test_the_value_gate_clusters_by_game_and_needs_the_upper_bound():
    import joint_pv_train as train
    games = np.repeat(np.arange(400), 10)
    known = np.full(4000, .5)
    assert train.value_gate(np, known - .001, known, games)['value_ok']
    assert not train.value_gate(np, known + .001, known, games)['value_ok']
    noisy = known + np.repeat(np.random.default_rng(0).normal(0, .1, 400), 10)   # one shift per game
    gate = train.value_gate(np, noisy, known, games)
    assert gate['games'] == 400 and gate['ci95'][1] - gate['ci95'][0] > .015   # not the 10x narrower row interval


def test_training_runs_end_to_end_on_tiny_data(tmp_path):
    pytest.importorskip('torch')
    import json

    import joint_pv_train as train
    data, root = fake_data(tmp_path)
    run = tmp_path / 'run'
    try:
        train.main(['--data', str(data), '--val', 'test-0000', '--value-root', str(root), '--run', str(run),
                    '--epochs', '1', '--batch', '64', '--device', 'cpu', '--incumbent',
                    'checkpoints/value-c01vm'])
    except FileNotFoundError as exc:
        pytest.skip(f'needs the local value export: {exc}')
    log = json.loads((run / 'log.json').read_text())
    assert log['epochs'][0]['step'] == 8 and log['epochs'][0]['value']['games'] == 6 and (run / 'net.pt').exists()
    assert sum(log['value_coverage'].values()) == log['value_rows'] == 480


def test_menu_probe_reads_missing_moves_apart_from_offers():
    import joint_pv_menu_probe as probe
    logp = {jp.END: np.log(.2), jp.KNIGHT: np.log(.5), jp.ROAD + 3: np.log(.1), jp.OFFER: np.log(.2)}
    row = probe.compare(None, 0, logp, {jp.END, jp.ROAD + 3}, jp.END)
    assert row['kind'] == 'card' and row['best_missing'] and not row['best_picked']
    assert row['missing_mass'] == pytest.approx(.625) and row['offer_mass'] == pytest.approx(.2)
    assert row['missing_kinds'] == ['card']


def test_policy_loss_takes_per_decision_weights():
    torch = pytest.importorskip('torch')
    import joint_pv_train as train
    logits, label = torch.randn(6, 5, generator=torch.Generator().manual_seed(0)), torch.tensor([0, 1, 2, 3, 4, 0])
    plain = torch.nn.functional.cross_entropy(logits, label)
    assert torch.allclose(train.policy_loss(torch, logits, label, torch.full((6,), 3.)), plain)
    only = train.policy_loss(torch, logits, label, torch.tensor([0., 0., 1., 0., 0., 0.]))
    assert torch.allclose(only, torch.nn.functional.cross_entropy(logits[2:3], label[2:3]))


@pytest.mark.parametrize('layers', [0, 2])
def test_a_frozen_head_leaves_the_served_value_bit_identical(layers):
    torch = pytest.importorskip('torch')
    served = ROOT / 'checkpoints/value-c01vm'
    if not Path(f'{served}.npz').exists():
        pytest.skip('needs the local value export')
    net = jp.make_head(torch, str(served), layers).train()
    before = {k: v.clone() for k, v in net.trunk.state_dict().items()}
    x = torch.rand(64, jp.V3_WIDTH + jp.EXTRA)
    x[:, jp.V3_WIDTH - 41:] = 0
    value = net(x)[1].clone()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(3):
        opt.zero_grad()
        net(x)[0].logsumexp(1).mean().backward()
        opt.step()
    assert all(torch.equal(v, before[k]) for k, v in net.trunk.state_dict().items())
    assert torch.equal(net(x)[1], value)
    changed = x.clone()
    changed[:, jp.V3_WIDTH - 41 + 31] = .1   # a pending offer reaches the head though the served net ignores it
    assert torch.equal(net(changed)[1], value) and not torch.equal(net(changed)[0], net(x)[0])


def test_advantage_credits_each_seats_own_decisions():
    import joint_pv_policy as policy
    value = np.array([.2, .5, .4, .3, .3])
    game, seat, win = np.array([1, 1, 1, 1, 2]), np.array([0, 0, 0, 1, 1]), np.array([1, 1, 1, 0, 1])
    lam = .9
    a = policy.advantage(np, value, win, game, seat, lam)
    last = 1 - .4
    assert a == pytest.approx([.3 + lam * (-.1 + lam * last), -.1 + lam * last, last, 0 - .3, 1 - .3])
    assert policy.advantage(np, value, win, game, seat, 1.) == pytest.approx(win - value)   # the plain result


def test_weights_compare_moves_only_within_their_group():
    """Groups with very different advantages (setup under a value net that never saw it) keep equal mean weight; within a
    group a better outcome weighs more; relabelled moves weigh 1; a thin group is judged with the pooled one."""
    import joint_pv_policy as policy
    rng = np.random.default_rng(0)
    n = 6000
    lineup = np.repeat([0, 1, 1], n)
    turn, phase = np.repeat([5, 70, 70], n), np.repeat([0, 3, 3], n)
    lineup[-20:] = 2   # 20 rows of a third lineup
    adv = np.r_[rng.normal(-.35, .02, n), rng.normal(.02, .2, 2 * n)]
    same = np.ones(3 * n, bool)
    same[::50] = False
    ids = policy.group_ids(np, lineup, turn, phase)
    table = policy.grouping(np, lambda: iter([(adv[i], same[i], [g[i] for g in ids]) for i in np.array_split(
        np.arange(3 * n), 7)]))
    w = policy.weight(np, adv, same, ids, table)
    for g in (lineup == 0, lineup == 1):
        assert w[g & same].mean() == pytest.approx(1, abs=1e-3)
        assert np.corrcoef(w[g & same], adv[g & same])[0, 1] > .8
    assert (w[~same] == 1).all() and w.min() > 0 and w.max() < 5
    thin = (lineup == 2) & same
    pooled = table[ids[1][-1]]
    assert w[thin] == pytest.approx(policy.raw_weight(np, adv[thin], np.tile(pooled[1:3], (thin.sum(), 1))) / pooled[3])


@pytest.mark.parametrize('arch, rate', [('H2', 1e-3), ('W256', 1e-3 * .5 ** .5)])
def test_policy_training_and_export_end_to_end(tmp_path, arch, rate):
    torch = pytest.importorskip('torch')
    import json

    import joint_pv_policy as policy
    served = ROOT / 'checkpoints/value-c01vm'
    if not Path(f'{served}.npz').exists():
        pytest.skip('needs the local value export')
    import joint_pv_extract as extract
    data, _ = fake_data(tmp_path)
    val = tmp_path / 'val'   # advantages and groups cover the training folder only
    val.mkdir()
    (val / 'EXTRACT.json').write_text('{}')
    for p in list(data.glob('test-*')):
        p.rename(val / p.name)
    for folder in (data, val):
        extract.finish(folder, extract.folder_parts(folder))
    common = ['--data', str(data), str(val), '--val', 'test-0000', '--served', str(served), '--device', 'cpu', '--batch', '64',
              '--epochs', '1', '--arch', arch]
    policy.main(['weigh', '--data', str(data), '--served', str(served), '--device', 'cpu', '--out', str(tmp_path / 'adv')])
    policy.main(['group', '--data', str(data), '--served', str(served), '--weights', str(tmp_path / 'adv')])
    assert json.loads((tmp_path / 'adv/GROUPS.json').read_text())['report']['between_group_share'] < 1e-6
    for name, extra in (('P', []), ('W', ['--weights', str(tmp_path / 'adv')])):
        policy.main(['train', *common, '--run', str(tmp_path / name), *extra])
        log = json.loads((tmp_path / name / 'log.json').read_text())
        assert log['decisions_per_epoch'] == 480 and log['value_tensors_equal']
        assert float(log['args']['lr_head']) == pytest.approx(rate)
        stem = policy.export(tmp_path / name, name, out=tmp_path)
        net = jp.load(str(stem))
        x = np.random.default_rng(0).random((4, jp.V3_WIDTH + jp.EXTRA)).astype(np.float32)
        x[:, jp.V3_WIDTH - 41:] = 0
        want = jp.logits(jp.make_net(torch, str(served)).eval(), x)[1]
        assert np.array_equal(jp.logits(net, x)[1], want)   # the served value, bit for bit
        assert jp.served_stem(str(stem)) == str(served)


def test_real_request_settings_keep_each_parts_own_count(tmp_path):
    """Codex on ff7497bf: ``settings`` merged into a receipt must not replace the part's 250 games by the request's 1000."""
    import json
    from types import SimpleNamespace

    import joint_pv_extract as extract
    import joint_pv_reconcile as reconcile
    root, out = tmp_path / 'root', tmp_path / 'out'
    root.mkdir()
    (root / 'DONE.json').write_text('{}')
    want = extract.settings(root, True, ['train-0000'], 1000)
    extract.bind(out, want)
    refused = 3

    def results(f, jobs, chunksize):
        for i, _ in enumerate(jobs):
            yield ({'error': f'{i}: ValueError: buildRoad disagrees with the log'} if i < refused else
                   {'data': {'label': np.arange(2)}, 'counts': {}, 'seconds': 0.})
    names = [f'train-0000-{i:02d}' for i in range(4)]
    for i, name in enumerate(names):
        extract.part(SimpleNamespace(map=results), out, name, range(250), {**want, 'slice': [250 * i, 250 * (i + 1)]})
    extract.finish(out, names)
    assert [json.loads((out / f'{n}.json').read_text())['games'] for n in names] == [250] * 4
    reconcile.check(out, 1)   # 12 of 1,000
    text = (out / 'train-0000-01.json').read_text()
    for change, message in (({'errors': ['0: x'] * 13}, 'over the limit'), ({'slice': [250, 499]}, 'do not cover')):
        (out / 'train-0000-01.json').write_text(json.dumps({**json.loads(text), **change}))
        with pytest.raises(ValueError, match=message):
            reconcile.check(out, 1)
    (out / 'train-0000-01.json').write_text(json.dumps({**json.loads(text), 'games': 1000}))   # an old receipt
    reconcile.check(out, 1)
    with pytest.raises(ValueError, match='2 shards'):
        (out / 'EXTRACT.json').write_text(json.dumps({**want, 'shards': ['train-0000', 'train-0001']}))
        reconcile.check(out, 1)


def test_setup_and_relabelled_decisions_are_never_weighted(tmp_path):
    import joint_pv_policy as policy
    part, folder = tmp_path / 'a' / 'train-0000-00.npz', tmp_path / 'adv'
    part.parent.mkdir()
    folder.mkdir()
    phase = np.arange(len(jp.PHASES), dtype=np.int8)
    np.savez(part, lineup=phase * 0, turn=phase * 0 + 5, phase=phase)
    np.savez(folder / policy.side_name(part), adv=np.ones(len(phase)), same=phase != 4)
    weighted = policy.side_rows(np, folder, part)[1]
    assert [jp.PHASES[i] for i in np.flatnonzero(~weighted)] == ['setup_settlement', 'setup_road', 'discard']


def test_a_frozen_trunk_reads_every_phase_like_the_served_context():
    """Phase, offer and free-road inputs never varied when the served net trained, so it stores a 1e-6 divisor for them.
    In every phase the trunk must see finite inputs, give the value of the end_turn context, and still tell boards apart."""
    torch = pytest.importorskip('torch')
    import encoding_v3 as ev3
    from joint_pv_seats import world_of
    served = ROOT / 'checkpoints/value-c01vm'
    if not Path(f'{served}.npz').exists():
        pytest.skip('needs the local value export')
    trunk = jp.make_head(torch, str(served), 2).eval().trunk
    rows = {}
    for seed in range(12):
        for _, view, _s in positions(seed, offers=True):
            rows.setdefault(view.phase, []).append(jp.input_row(view, world_of(view)))
    assert set(rows) == set(jp.PHASES)
    never = trunk.sd == 1
    for name, x in rows.items():
        x = torch.from_numpy(np.stack(x[:200]))
        end = x.clone()
        g = ev3.XG0
        end[:, g + ev3.G_ROLLED], end[:, g + ev3.G_PHASE:g + ev3.GX] = 1, 0
        end[:, g + ev3.G_PHASE + jp.PHASES.index('actions')] = 1
        with torch.inference_mode():
            assert ((x[:, :jp.V3_WIDTH] - trunk.mean) / trunk.sd)[:, never].abs().max() <= 1
            h, h_end = trunk.tokens(x), trunk.tokens(end)
        assert torch.equal(trunk.value(h), trunk.value(h_end)), name
        assert h.std(0).mean() > .01, name


def test_the_policy_seat_builds_the_rows_training_saw_in_every_phase(tmp_path, monkeypatch):
    """The same decision through the extractor's teacher and through the playing seat gives the same input and choices."""
    torch = pytest.importorskip('torch')
    from types import SimpleNamespace

    import joint_pv_extract as extract
    from joint_pv_seats import PolicyOnly, world_of
    stem, seen, served = artifact(torch, tmp_path), {}, []
    monkeypatch.setattr(jp, 'logits', lambda net, rows: (served.append(rows[0]) or np.zeros((1, jp.N_ACTIONS)), None))
    for seed in range(12):
        teachers = [extract.Teacher(SimpleNamespace(_world=world_of), False) for _ in range(4)]
        seats = [PolicyOnly(stem, random.Random(i)) for i in range(4)]
        for _game, view, seat in positions(seed, offers=True):
            served.clear()
            opts, _ = seats[seat].scored(view, seat)
            teacher, before = teachers[seat], len(teachers[seat].rows)
            offer = next((a for a in opts.values() if a['type'] == 'offer_trade'), None)
            teacher.queue = [dict(offer or next(iter(opts.values())))]
            teacher.choose(view, seat)
            if offer:   # both remember the offer for the seat's next decision this turn
                seats[seat].made.append(jp.action_index(offer, seat) - jp.OFFER)
            assert seats[seat].made == teacher.made
            if len(teacher.rows) > before:
                assert np.array_equal(served[0], teacher.rows[-1][0]) and sorted(opts) == teacher.rows[-1][1]
                seen[view.phase] = seen.get(view.phase, 0) + 1
    assert set(seen) == set(jp.PHASES)
