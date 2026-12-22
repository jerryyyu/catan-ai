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
    missing.with_suffix('.json').write_text('{"rows": 10}')
    threading.Thread(target=train.produce, daemon=True,
                     args=(np, [missing], ['x'], 8, .25, .02, 3, 0, q, threading.Event())).start()
    with pytest.raises(RuntimeError, match='loader failed'):
        next(train.batches(q))


def fake_data(folder, games=6, rows=40):
    """Tiny decision parts and producer value shards with the fields the trainer reads."""
    import json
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
                 win=rng.integers(0, 2, n).astype(np.uint8), phase=np.full(n, 3, np.int8))
        (data / f'{name}.json').write_text(json.dumps({'rows': n}))
    for name in ('train-0000', 'train-0001', 'test-0000'):
        np.savez(root / f'{name}.npz', x=np.zeros((n, 1324), np.float16), ctx=np.zeros((n, 19), np.uint8),
                 y=rng.integers(0, 2, n).astype(np.uint8), game=np.repeat(np.arange(games), rows).astype(np.int32),
                 final_vp=rng.integers(2, 11, (n, 4)).astype(np.uint8), rank=rng.integers(1, 5, n).astype(np.uint8))
    return data, root


def test_value_batches_read_every_row_once_before_repeating(tmp_path, monkeypatch):
    import itertools
    import threading

    import joint_pv_train as train
    monkeypatch.setattr(train, 'load_value', lambda _np, k: {'y': np.arange(k * 10, k * 10 + 10)})
    got = train.value_batches(np, [0, 1, 2], 4, np.random.default_rng(1), threading.Event())
    seen = np.concatenate([b['y'] for b in itertools.islice(got, 7)])
    assert len(set(seen.tolist())) == 28   # 30 rows in 3 shards: the first 28 are all different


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
                    '--epochs', '1', '--batch', '64', '--value-share', '0.5', '--device', 'cpu'])
    except FileNotFoundError as exc:
        pytest.skip(f'needs the local value export: {exc}')
    log = json.loads((run / 'log.json').read_text())
    assert log['epochs'][0]['step'] == 15 and log['epochs'][0]['value']['games'] == 6 and (run / 'net.pt').exists()


def test_menu_probe_reads_missing_moves_apart_from_offers():
    import joint_pv_menu_probe as probe
    logp = {jp.END: np.log(.2), jp.KNIGHT: np.log(.5), jp.ROAD + 3: np.log(.1), jp.OFFER: np.log(.2)}
    row = probe.compare(None, 0, logp, {jp.END, jp.ROAD + 3}, jp.END)
    assert row['kind'] == 'card' and row['best_missing'] and not row['best_picked']
    assert row['missing_mass'] == pytest.approx(.625) and row['offer_mass'] == pytest.approx(.2)
    assert row['missing_kinds'] == ['card']
