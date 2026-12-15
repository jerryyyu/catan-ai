"""Encoder v3 (encoding_v3): v2 unchanged, determinism, symmetry, hidden-information boundary, tiles routing
with a v2-compatible load, the serving row map and the records re-encode producer."""
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from catan_ai.bots import make_policy  # noqa: E402
from catan_ai.encoding import encode, encode_world, encode_world_purchase_variants, size  # noqa: E402
from catan_ai.engine import Game, Resource  # noqa: E402
from catan_ai.experiments import source_files  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from catan_ai.parameter_planner import DEFAULT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import encoding_v3 as e3  # noqa: E402
POLICY = 'planner_offer_accept'
# sha256 of every seat-0..3 encoder-v2 row (float64 bytes) along seed 11's planner_offer_accept game to turn 120,
# computed on origin/main 3bee22f (encoding.py untouched by encoder v3).
V2_GOLDEN = '888560d4412aa178a3f5f7be96cf5bc98abec5522d91da76dd8651197c228d81'


@pytest.fixture(autouse=True)
def checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _walk(seed, turns, every=1):
    """Yield (game, seat, view, bot) at each decision of a seeded planner_offer_accept game."""
    game = Game.new(list('abcd'), seed)
    bots = [make_policy(POLICY, seed * 17 + i + 1) for i in range(4)]
    step = 0
    while game.winner is None and game.turn < turns:
        seat = game.current
        view = Observation.for_policy(game, seat, bots[seat])
        if step % every == 0:
            yield game, seat, view, bots[seat]
        game.apply(seat, bots[seat].choose(view, seat))
        step += 1


def _v2_digest():
    h = hashlib.sha256()
    for _game, _seat, view, bot in _walk(11, 120):
        h.update(struct.pack(f'{size()}d', *encode(view, bot._world(view))))
    return h.hexdigest()


def test_v2_is_unchanged():
    assert size() == e3.V2_WIDTH == 1324
    assert _v2_digest() == V2_GOLDEN


def test_v3_prefix_is_v2_and_width_and_determinism():
    seen_phases = set()
    for _game, _seat, view, bot in _walk(5, 80, every=3):
        world = bot._world(view)
        x3 = e3.encode_v3(view, world)
        assert len(x3) == e3.size() == e3.WIDTH == 1797
        assert x3[:1324] == encode(view, world)
        assert x3 == e3.encode_v3(view, world)
        seen_phases.add(view.phase)
        assert x3[e3.XG0 + e3.G_PHASE + e3.PHASES.index(view.phase)] == 1.0
    assert {'actions', 'roll', 'setup_settlement'} <= seen_phases
    a = [e3.encode_v3(v, b._world(v)) for _, _, v, b in _walk(9, 40, every=5)]
    b = [e3.encode_v3(v, b._world(v)) for _, _, v, b in _walk(9, 40, every=5)]
    assert a == b


def test_pool_matches_deck_prior_and_values_are_bounded():
    from catan_ai.purchase_scoring import deck_prior
    for _game, seat, view, bot in _walk(3, 150, every=2):
        x3 = e3.encode_v3(view, bot._world(view))
        prior = dict(deck_prior(view, seat))
        pool = [round(x3[e3.XG0 + e3.G_POOL + i] * e3.DECK[i]) for i in range(5)]
        if sum(pool):
            assert pool == [prior.get(c, 0) for c in e3.CARDS]
        ext = np.asarray(x3[e3.V2_WIDTH:])
        assert ext.min() >= 0 and ext[: e3.XG0 - e3.V2_WIDTH].max() <= 1


def test_hidden_information_redeal_leaves_v3_unchanged():
    """Opponents' resource hands (same counts) and hidden development cards (types, and the deck they came from)
    are redealt; the v3 row of every seat's own view is unchanged."""
    checked = 0
    for game, seat, view, bot in _walk(21, 160, every=4):
        base = e3.encode_v3(view, bot._world(view))
        clone = game.clone(copy_events=True)
        rng = random.Random(checked)
        for s in range(4):
            if s == seat:
                continue
            hand = clone.players[s].resources
            cards = [r for r in Resource for _ in range(hand[r])]
            pool = cards + [r for r in Resource for _ in range(2)]
            new = rng.sample(pool, len(cards))
            for r in Resource:
                hand[r] = new.count(r)
            hidden = list(clone.deck) + [c for c, _ in clone.players[s].development]
            rng.shuffle(hidden)
            clone.players[s].development = [(hidden.pop(), t) for _, t in clone.players[s].development]
            clone.deck = hidden
        v2 = Observation.for_policy(clone, seat, bot)
        assert e3.encode_v3(v2, bot._world(v2)) == base
        checked += 1
    assert checked > 10


def test_p_any_vp_is_the_hypergeometric_tail_and_belief_shares_sum_to_one():
    from math import comb
    rng = np.random.default_rng(3)
    pools = rng.integers(0, 6, size=(400, 5))
    held = rng.integers(0, 8, size=(400, 3))
    got = e3.p_any_vp(pools, held)
    for p, h, g in zip(pools, held, got):
        u, k = int(p.sum()), int(p[0])
        for hi, gi in zip(h, g):
            want = 0.0 if k == 0 or hi == 0 else 1.0 if hi > u - k else 1 - comb(u - k, hi) / comb(u, hi)
            assert gi == pytest.approx(want, abs=1e-12)
    share = e3.belief_share(pools)
    assert np.allclose(share.sum(1), np.where(pools.sum(1) > 0, 1.0, 0.0))


def _belief(x3):
    px = np.asarray(x3[e3.XP0:e3.XG0]).reshape(4, e3.PX)
    return px[:, e3.P_HELD:e3.P_HELD + 5] * np.asarray(e3.DECK), px[:, e3.P_VP]


def test_dev_card_belief_is_public_deck_math_and_survives_a_redeal():
    """Per opponent: expected held cards by type = public held count x the type's share of the unseen pool (deck
    minus our hand minus every publicly played card), P(>= 1 VP) hypergeometric; ours exact. Redealing every
    opponent's actual development cards (types, and the deck they came from) leaves all of it unchanged."""
    from math import comb
    checked = informative = 0
    for game, seat, view, bot in _walk(31, 220, every=3):
        x3 = e3.encode_v3(view, bot._world(view))
        held, p_vp = _belief(x3)
        pool = np.asarray([x3[e3.XG0 + e3.G_POOL + i] * e3.DECK[i] for i in range(5)]).round()
        mine = [card for card, _ in game.players[seat].development]
        assert held[0] == pytest.approx([mine.count(c) for c in e3.CARDS]) and p_vp[0] == ('victory_point' in mine)
        u, k = pool.sum(), pool[0]
        for rel in range(1, 4):
            h = view.players[(seat + rel) & 3].development_count
            assert held[rel] == pytest.approx(h * pool / u if u else np.zeros(5))
            want = 0.0 if k == 0 or h == 0 else 1.0 if h > u - k else 1 - comb(int(u - k), h) / comb(int(u), h)
            assert p_vp[rel] == pytest.approx(want)
            informative += h > 0
        clone = game.clone(copy_events=True)
        rng = random.Random(checked)
        for s in range(4):
            if s != seat:
                hidden = list(clone.deck) + [c for c, _ in clone.players[s].development]
                rng.shuffle(hidden)
                clone.players[s].development = [(hidden.pop(), t) for _, t in clone.players[s].development]
                clone.deck = hidden
        redealt = Observation.for_policy(clone, seat, bot)
        again = e3.encode_v3(redealt, bot._world(redealt))
        assert np.array_equal(np.asarray(again[e3.XP0:e3.XG0]), np.asarray(x3[e3.XP0:e3.XG0])) and again == x3
        checked += 1
    assert checked > 20 and informative > 5


def test_seat_rows_rotate_the_public_history_to_the_rows_perspective():
    """``V3Rows(view, other)`` (the trade-answer value arm's proposer rows): played-card history as that seat sees
    it, its own-card columns read off the row, end_turn projection."""
    checked = 0
    for game, seat, view, bot in _walk(17, 260, every=2):
        if view.phase != 'actions':
            continue
        world = bot._world(view)
        for other in range(4):
            if other == seat:
                continue
            row = e3.V3Rows(view, other)([encode_world(world, other)])[0]
            theirs = e3.context(Observation.for_policy(game, other, bot))
            played = np.asarray(row[e3.XP0:e3.XG0]).reshape(4, e3.PX)[:, :3] * 2
            assert np.array_equal(played, np.asarray(theirs.played, dtype=float))
            g = row[e3.XG0:]
            assert g[e3.G_PHASE + e3.PHASES.index('actions')] == 1 and g[e3.G_ROLLED] == 1 and g[e3.G_BOUGHT] == 0
            checked += any(map(any, theirs.played))
    assert checked > 0


def test_symmetries_are_bijections_and_extend_is_equivariant():
    board = Game.new(list('abcd'), 0).board
    from catan_ai.encoding import symmetry_permutations as v2_perms
    perms = e3.symmetry_permutations(board)
    assert len(perms) == 12
    for p3, p2 in zip(perms, v2_perms(board)):
        assert sorted(p3) == list(range(e3.WIDTH)) and p3[:1324] == list(p2)
        assert p3[e3.XP0:] == list(range(e3.XP0, e3.WIDTH))   # player and global blocks never move
    rows, ctxs = [], []
    for _, _, view, bot in _walk(4, 120, every=9):
        rows.append(encode(view, bot._world(view)))
        ctxs.append(e3.context(view))
    assert len(rows) > 5
    for x2, ctx in zip(rows, ctxs):
        x3 = e3.extend([x2], ctx)[0]
        for p3, p2 in zip(perms, v2_perms(board)):
            sym2 = np.asarray(x2)[p2]
            moved = ctx
            if ctx.phase == 'setup_road':   # the pending vertex is a board position: move it too
                vmap = {(p2[e3.V0 + w * 14] - e3.V0) // 14: w for w in range(54)}
                moved = e3.replace(ctx, pending_vertex=vmap[ctx.pending_vertex])
            got = e3.extend([sym2], moved)[0]
            assert np.array_equal(got, x3[p3]), np.flatnonzero(got != x3[p3])[:10]


def test_tokens_route_new_columns_to_the_right_tokens():
    from catan_ai.tiles_value import tile_geometry, tile_index
    board = Game.new(list('abcd'), 0).board
    tiles, players, glob = e3.token_index(board)
    assert [len(t) for t in tiles] == [158] * 19 and [len(p) for p in players] == [27 + e3.PX] * 4 and len(glob) == 61
    for t, (row, (corners, sides)) in enumerate(zip(tiles, tile_geometry(board))):
        assert row[:116] == tile_index(board)[t]
        assert row[116:152] == [e3.XV0 + v * 6 + j for v in corners for j in range(6)]
        assert row[152:] == [e3.XE0 + e for e in sides]
    covered = {i for row in tiles for i in row} | {i for row in players for i in row} | set(glob)
    assert covered == set(range(e3.WIDTH))      # every column reaches a token
    assert players[1][27:] == list(range(e3.XP0 + e3.PX, e3.XP0 + 2 * e3.PX))
    assert glob[20:] == list(range(e3.XG0, e3.WIDTH))


def _random_v2_weights(rng, d=128):
    w = {'tile.weight': rng.normal(0, .05, (d, 116)), 'tile.bias': rng.normal(0, .05, d),
         'player.weight': rng.normal(0, .05, (d, 27)), 'player.bias': rng.normal(0, .05, d),
         'glob.weight': rng.normal(0, .05, (d, 20)), 'glob.bias': rng.normal(0, .05, d),
         'pos': rng.normal(0, .02, (24, d)), 'kind': rng.normal(0, .02, (3, d)),
         'norm.weight': np.ones(d), 'norm.bias': np.zeros(d), 'head.weight': rng.normal(0, .05, (1, d)),
         'head.bias': np.zeros(1)}
    for i in range(4):
        p = f'encoder.layers.{i}'
        w.update({f'{p}.norm1.weight': np.ones(d), f'{p}.norm1.bias': np.zeros(d),
                  f'{p}.self_attn.in_proj_weight': rng.normal(0, .05, (3 * d, d)),
                  f'{p}.self_attn.in_proj_bias': np.zeros(3 * d),
                  f'{p}.self_attn.out_proj.weight': rng.normal(0, .05, (d, d)),
                  f'{p}.self_attn.out_proj.bias': np.zeros(d),
                  f'{p}.norm2.weight': np.ones(d), f'{p}.norm2.bias': np.zeros(d),
                  f'{p}.linear1.weight': rng.normal(0, .05, (256, d)), f'{p}.linear1.bias': np.zeros(256),
                  f'{p}.linear2.weight': rng.normal(0, .05, (d, 256)), f'{p}.linear2.bias': np.zeros(d)})
    return w


def test_v2_net_is_untouched_and_a_zero_extended_v3_net_computes_it():
    from catan_ai.tiles_value import TilesValueNet, tile_index
    from tiles_value_v3 import TilesValueNetV3
    rng = np.random.default_rng(7)
    w2 = _random_v2_weights(rng)
    mean2, sd2 = rng.normal(0, .1, 1324), rng.uniform(.5, 2, 1324)
    types = np.asarray([0] * 19 + [1] * 4 + [2])
    v2 = TilesValueNet.from_arrays(w2, mean2, sd2, tile_index(), w2['pos'] + w2['kind'][types])
    rows2 = [encode(v, b._world(v)) for _, _, v, b in _walk(6, 60, every=7)]
    before = v2.logits(rows2)
    w3 = dict(w2)
    w3['tile.weight'] = np.concatenate([w2['tile.weight'], np.zeros((128, 42))], 1)
    w3['player.weight'] = np.concatenate([w2['player.weight'], np.zeros((128, 9))], 1)
    w3['glob.weight'] = np.concatenate([w2['glob.weight'], np.zeros((128, 41))], 1)
    v3 = TilesValueNetV3.from_arrays(w3, np.concatenate([mean2, np.zeros(473)]), np.concatenate([sd2, np.ones(473)]))
    rows3 = [e3.encode_v3(v, b._world(v)) for _, _, v, b in _walk(6, 60, every=7)]
    assert np.allclose(v3.logits(rows3), before, atol=1e-10)
    assert np.array_equal(v2.logits(rows2), before)         # v2 serving unchanged after the v3 module is used
    assert type(v2) is TilesValueNet and v2._native_engine is None


def test_v2_checkpoint_still_loads_and_serves_identically():
    from catan_ai.tiles_value import TilesValueNet, load_tiles_value_net
    stem = ROOT / 'checkpoints' / 'value_tiles_v1'
    if not Path(f'{stem}.npz').exists():
        pytest.skip('local v2 export absent (weights stay local)')
    import tiles_value_v3  # noqa: F401
    net = load_tiles_value_net(stem)
    assert type(net) is TilesValueNet and net.parity_max_abs_diff < 1e-4


def test_serving_rows_equal_the_encoder_at_end_turn_and_follow_purchases():
    checked = 0
    for _game, seat, view, bot in _walk(8, 200):
        if view.phase != 'actions' or view.trade_offer is not None:
            continue
        world = bot._world(view)
        serve = e3.V3Rows(view)
        assert np.array_equal(serve([encode(view, world)])[0], np.asarray(e3.encode_v3(view, world)))
        assert np.array_equal(serve([encode_world(world, seat)])[0][:1324], np.asarray(encode_world(world, seat)))
        bought = serve(encode_world_purchase_variants(world, seat, ['knight', 'victory_point']))
        base = serve([encode(view, world)])[0]
        g = e3.XG0
        assert bought[0][g + e3.G_BOUGHT] == base[g + e3.G_BOUGHT] + 1
        assert bought[0][g + e3.G_PLAYABLE] == base[g + e3.G_PLAYABLE]       # a bought knight is not playable
        assert bought[1][e3.XP0 + e3.P_HELD] == base[e3.XP0 + e3.P_HELD] + .2
        checked += 1
    assert checked > 5


def test_records_rebuild_equals_the_producer_rows_without_a_policy_decision(monkeypatch):
    import direct_shards
    import value_rows_v3
    for seed in (210, 211):
        produced = direct_shards.play_direct((seed, POLICY, 'end_turn', 3, 1000, None))
        record = json.loads(produced[8])
        from catan_ai import bots as bots_mod
        real = bots_mod.make_policy

        def no_choose(name, rng=None, real=real):
            bot = real(name, rng)
            bot.choose = lambda *_: (_ for _ in ()).throw(AssertionError('rebuild called the policy'))
            return bot
        monkeypatch.setattr(bots_mod, 'make_policy', no_choose)
        game, rows = value_rows_v3.rebuild_game(record, POLICY, 3, 1000)
        monkeypatch.setattr(bots_mod, 'make_policy', real)
        assert (game.winner, game.turn) == (record['winner'], record['turns'])
        assert [r[0] for r in rows] == produced[1]
        assert [[r[3], r[2]] for r in rows] == [[k[0], k[1]] for k in produced[3]]
        for x2, x3, _, _ in rows:
            assert list(x3[:1324]) == x2 and len(x3) == e3.WIDTH


def test_torch_v3_net_matches_numpy_serving_and_symmetry_gather():
    torch = pytest.importorskip('torch')
    import tiles_v3
    from tiles_value_v3 import TilesValueNetV3
    torch.manual_seed(0)
    net = tiles_v3.make_net_v3(torch).eval()
    state = {k: v.detach().numpy() for k, v in net.state_dict().items()}
    assert state['tile.weight'].shape == (128, 158) and state['player.weight'].shape == (128, 36)
    assert state['glob.weight'].shape == (128, 61)
    w = {k: v for k, v in state.items() if k not in ('tidx', 'pidx', 'gidx', 'types')}
    rows = np.asarray([e3.encode_v3(v, b._world(v)) for _, _, v, b in _walk(2, 60, every=6)])
    mean, sd = rows.mean(0), rows.std(0) + 1
    served = TilesValueNetV3.from_arrays(w, mean, sd).logits(rows)
    with torch.no_grad():
        ref = net((torch.from_numpy(rows).float() - torch.from_numpy(mean).float()) / torch.from_numpy(sd).float())
    assert np.allclose(served, ref.double().numpy(), atol=1e-4)
    perms = tiles_v3.symmetry_index_v3(torch)
    assert tuple(perms.shape) == (12, e3.WIDTH) and torch.equal(perms[0], torch.arange(e3.WIDTH))


def _twin_roots(tmp, name, lo, n, rows=3):
    """A v2 root and its v3 re-encode (same games, labels and order), as value_rows_v3 would seal them."""
    import reencode_v2
    rng = np.random.default_rng(lo)
    out = {}
    data = {split: [(s, [rng.normal(size=1324) for _ in range(rows)], [int(rng.random() < .4) for _ in range(rows)])
                    for s in range(a, a + k)] for split, (a, k) in {'train': (lo, n), 'test': (lo + n, 6)}.items()}
    for enc in ('v2', 'v3'):
        root = tmp / f'{name}-{enc}'
        root.mkdir()
        decl = {'roots': [{'root': name}], 'point': 'end_turn', 'stride': 3, 'max_turns': 1000, 'shard_games': n,
                'split': {'train': [lo, n], 'test': [lo + n, 6]}}
        for split, games in data.items():
            res = [(s, [x if enc == 'v2' else np.concatenate([x, rng.random(e3.WIDTH - 1324)]) for x in xs], ys,
                    [(1, 0, 0., 0.)] * rows, 'h', False) for s, xs, ys in games]
            reencode_v2.write_shard(root, split, 0, [g[0] for g in games], res)
        (root / 'DONE.json').write_text(json.dumps({'config': {**decl, **({'encoder': 'v3'} if enc == 'v3' else {})}}))
        (tmp / f'{name}-{enc}.json').write_text(json.dumps(decl))
        out[enc] = {'shards': str(root), 'declaration': str(tmp / f'{name}-{enc}.json')}
    return out


def test_value_arms_trains_v3_beside_its_matched_v2_control_and_the_gate_pairs_them(tmp_path):
    torch = pytest.importorskip('torch')
    import value_arms as va
    import value_v3_gate
    cfg = json.loads((ROOT / 'experiments' / 'value-t16v3.json').read_text())
    a, b = _twin_roots(tmp_path, 'a', 100, 12), _twin_roots(tmp_path, 'b', 300, 12)
    cfg['roots'] = {'a': a['v2'], 'a3': a['v3'], 'b': b['v2'], 'b3': b['v3']}
    cfg['selection'] = ['a', 'a3']
    cfg['common'].update(validation_games=3, batch=8)
    cfg['arms'] = {'v3': {'encoder': 'v3', 'data': ['a3', 'b3']}, 'ctl': {'data': ['a', 'b']}}
    cfg['out_dir'] = str(tmp_path / 'o')
    cfg['gate'] = {'candidate': 'v3', 'control': 'ctl', 'tests': {'a3': {'twin': 'a', 'lcb_gt': -0.005}},
                   'gain': {'root': 'a3', 'point_gt': 0.0}, 'reported_tests': {'b3': {'twin': 'b'}}}
    conf = tmp_path / 'v3.json'
    conf.write_text(json.dumps(cfg))
    for arm in ('v3', 'ctl'):
        out = va.main(['--config', str(conf), '--arm', arm, '--runs', '/', '--out', cfg['out_dir'],
                       '--device', 'cpu', '--epochs', '1'])
        assert out['fit_rows'] == 2 * 9 * 3
    saved = torch.load(tmp_path / 'o' / 'v3.pt', weights_only=False)
    assert saved['encoder'] == 'v3' and saved['mean'].shape[0] == e3.WIDTH
    gate_out = tmp_path / 'gate.json'
    value_v3_gate.main(['--config', str(conf), '--runs', '/', '--out', str(gate_out), '--device', 'cpu',
                        '--max-rows', '1000'])
    got = json.loads(gate_out.read_text())
    assert set(got['checks']) == {'a3_noninferior', 'a3_gain'} and got['pass'] is None and 'b3' in got['reported_parts']
    cfg['arms']['bad'] = {'encoder': 'v3', 'data': ['a', 'b']}   # a v3 arm on v2 shards is refused
    conf.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='the arm trains encoder v3'):
        va.main(['--config', str(conf), '--arm', 'bad', '--runs', '/', '--out', str(tmp_path / 'p'), '--device', 'cpu',
                 '--epochs', '1'])


def test_swap_seat_serves_a_pinned_v3_export_through_the_v2_rows_of_its_planner(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    import tiles_v3
    import value_swap_seat as vss
    from tiles_value_v3 import V3ServingNet
    torch.manual_seed(1)
    net = tiles_v3.make_net_v3(torch)
    pt = tmp_path / 'v3.pt'
    torch.save({'arm': 'tiles', 'encoder': 'v3', 'value_arm': 'x3', 'state': net.state_dict(),
                'mean': torch.zeros(e3.WIDTH), 'sd': torch.ones(e3.WIDTH), 'size': None, 'epoch': 0, 'smoke': False}, pt)
    stem = tmp_path / 'value-x3'
    tiles_v3.export(['--pt', str(pt), '--npz', f'{stem}.npz', '--meta', f'{stem}.meta.json', '--source-run', 'test'])
    meta = json.loads(Path(f'{stem}.meta.json').read_text())
    pin = ('x3', meta['npz_sha256'], hashlib.sha256(Path(f'{stem}.meta.json').read_bytes()).hexdigest(), meta['pt_sha256'])
    monkeypatch.setattr(vss, 'ROOT', Path('/'))
    key = str(stem)[1:]
    with pytest.raises(ValueError, match='hash mismatch'):        # a v3 export pinned as a v2 stem is refused
        monkeypatch.setitem(vss.PINS, key, pin)
        vss.verify(key)
    monkeypatch.delitem(vss.PINS, key)
    monkeypatch.setitem(vss.PINS_V3, key, pin)
    monkeypatch.setattr(vss, '_base', lambda base, rng: make_policy('planner_pv2_tiles', 3))
    if not (ROOT / 'checkpoints' / 'value_tiles_v1.npz').exists():
        pytest.skip('local v2 export absent for the base planner')
    bot = vss.make_planner(key, random.Random(0), dtype='float32')
    assert isinstance(bot.net, V3ServingNet) and bot.VALUE_ARM == 'x3' and bot.net.dtype_name == 'float32'
    scored = []
    inner = bot.net.inner.logits
    bot.net.inner.logits = lambda rows: scored.append(np.asarray(rows).shape) or inner(rows)
    for _game, seat, view, _ in _walk(12, 120):
        if view.phase == 'actions' and len(view.legal_actions(seat)) > 1:
            assert 'type' in bot.choose(view, seat)
    assert scored and all(shape[1] == e3.WIDTH for shape in scored)   # the planner's v2 rows reached the net as v3


def _sealed_source(tmp_path, stems=('test-0000', 'test-0001'), seal=('test-0000',), actions=True):
    """A source root whose DONE.json seals only ``seal``; every stem has an NPZ, a sidecar and a move-record file."""
    import gzip
    from train_value_v2 import file_sha256
    src = tmp_path / 'src'
    src.mkdir()
    done = {'shards': {}, 'shard_actions_sha256': {}}
    for stem in stems:
        np.savez(src / f'{stem}.npz', x=np.zeros((1, 1324), np.float16), y=np.zeros(1, np.uint8), game=np.zeros(1, np.int32))
        with gzip.open(src / f'{stem}.actions.jsonl.gz', 'wt') as f:
            f.write('{}\n')
        meta = {'npz_sha256': file_sha256(src / f'{stem}.npz'), 'actions_file': f'{stem}.actions.jsonl.gz',
                'actions_sha256': file_sha256(src / f'{stem}.actions.jsonl.gz')}
        (src / f'{stem}.json').write_text(json.dumps(meta))
        if stem in seal:
            done['shards'][stem] = meta['npz_sha256']
            if actions:
                done['shard_actions_sha256'][stem] = meta['actions_sha256']
    return src, done


def test_source_shards_must_be_in_the_sealed_inventory(tmp_path):
    """Codex HOLD on #461: test-0001 is on disk with a self-consistent sidecar but not in DONE.shards."""
    import value_rows_v3
    src, done = _sealed_source(tmp_path)
    meta, arrays = value_rows_v3.source_shard(src, done, 'test-0000')
    assert arrays['x'].shape == (1, 1324)
    with pytest.raises(ValueError, match='not in the sealed shard inventory'):
        value_rows_v3.source_shard(src, done, 'test-0001')
    tampered = json.loads((src / 'test-0000.json').read_text())
    tampered['npz_sha256'] = '0' * 64
    (src / 'test-0000.json').write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match='differs from its sealed digest'):
        value_rows_v3.source_shard(src, done, 'test-0000')


def test_native_records_need_the_sealed_move_record_digest(tmp_path):
    import value_rows_v3
    src, done = _sealed_source(tmp_path, actions=False)
    with pytest.raises(ValueError, match='no sealed move-record digest'):
        value_rows_v3.records_shard((src, done, tmp_path / 'out', 'test-0000', [0, 0], {'stride': 3, 'max_turns': 1000}))
    done['shard_actions_sha256']['test-0000'] = '0' * 64
    with pytest.raises(ValueError, match='move record differs from its sealed digest'):
        value_rows_v3.records_shard((src, done, tmp_path / 'out', 'test-0000', [0, 0], {'stride': 3, 'max_turns': 1000}))


def test_games_without_sampled_rows_verify_as_empty():
    import value_rows_v3
    arrays = {'x': np.zeros((2, 1324), np.float16), 'y': np.zeros(2, np.uint8), 'game': np.asarray([7, 7], np.int32)}
    index = value_rows_v3._by_game(arrays)
    assert value_rows_v3._verified('train-0000', 8, [], [], arrays, index) == []
    with pytest.raises(ValueError, match='rebuilt rows'):
        value_rows_v3._verified('train-0000', 7, [], [], arrays, index)


def test_trade_answer_value_arm_scores_the_proposer_rows_from_the_proposers_perspective():
    """v2 nets: one batch of four rows (Release 16 unchanged). A v3 net (``seat_rows``): our two rows under the root
    context, the proposer's two inside ``seat_rows(owner)``."""
    from contextlib import contextmanager
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT))
    from scripts import trade_answers_r15 as ta
    found = next(((s, v, b) for _, s, v, b in _walk(4, 400)
                  if v.phase == 'trade_response' and ta.answer_options(v)), None)
    if found is None:
        pytest.skip('no answerable offer in the walk')
    seat, view, bot = found
    calls = []

    class V3Like:
        current = None

        @contextmanager
        def seat_rows(self, s):
            self.current = s
            yield self
            self.current = None

    for net, want in ((SimpleNamespace(), [(4, None)]), (V3Like(), [(2, None), (2, view.trade_offer['owner'])])):
        calls.clear()
        planner = SimpleNamespace(net=net, _world=bot._world)
        planner._logits = lambda rows, p=planner: calls.append((len(rows), getattr(p.net, 'current', None))) or [0.0] * len(rows)
        ta.value_answer(planner, view, seat)
        assert calls == want


def test_r16_seat_with_a_v3_net_attests_float32_on_the_v3_kernel(tmp_path, monkeypatch):
    """The screen's candidate seat (``make_r15_ta_value_seat`` with a ``PINS_V3`` stem) under the bound float32 arena
    dtype: both value nets on Accelerate (``arena_tiles.attest``, no exemption) and the v3 kernel sealed."""
    torch = pytest.importorskip('torch')
    from catan_ai.arena_tiles import ACCEL_IDENTITY, ENV, identity
    from catan_ai.engine import BACKEND
    import tiles_v3
    from tiles_value_v3 import V3ServingNet, verify_native_accel_v3
    if BACKEND != 'cython' or not verify_native_accel_v3().HAS_ACCELERATE:
        pytest.skip('needs a Cython build with Apple Accelerate')
    if not all((ROOT / 'checkpoints' / f'{n}.npz').exists() for n in ('value-t15c', 'value_tiles_va_t12s',
                                                                      'value_tiles_va_p1', 'u158')):
        pytest.skip('local Release 16 weights absent')
    sys.path.insert(0, str(ROOT))
    from scripts import openhex_arena as cli
    from scripts import value_swap_seat as vss
    torch.manual_seed(2)
    pt = tmp_path / 'v3.pt'
    torch.save({'arm': 'tiles', 'encoder': 'v3', 'value_arm': 'x3', 'state': tiles_v3.make_net_v3(torch).state_dict(),
                'mean': torch.zeros(e3.WIDTH), 'sd': torch.ones(e3.WIDTH), 'size': None, 'epoch': 0, 'smoke': False}, pt)
    stem = tmp_path / 'value-x3'
    tiles_v3.export(['--pt', str(pt), '--npz', f'{stem}.npz', '--meta', f'{stem}.meta.json', '--source-run', 'test'])
    meta = json.loads(Path(f'{stem}.meta.json').read_text())
    key = str(stem.relative_to(tmp_path.anchor))
    monkeypatch.setattr(vss, 'ROOT', Path(tmp_path.anchor))
    monkeypatch.setitem(vss.PINS_V3, key, ('x3', meta['npz_sha256'],
                                           hashlib.sha256(Path(f'{stem}.meta.json').read_bytes()).hexdigest(),
                                           meta['pt_sha256']))
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    monkeypatch.setenv(ENV, 'float32')
    bot = vss.make_planner(key, random.Random(0), base=vss.FACTORY_BASES['make_r15_ta_value_seat'])
    assert isinstance(bot.net, V3ServingNet) and identity(bot) == ACCEL_IDENTITY and bot.TA == 'value'
    spec = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{key}'
    kernel = cli._accel_binary_v3([spec])
    assert kernel['tiles_v3_binary'].startswith('_tiles_accel_v3') and len(kernel['tiles_v3_binary_sha256']) == 64
    assert cli._accel_binary_v3([f'{cli.SWAP_MODULE}make_r15_ta_value_seat:checkpoints/value-t15c']) == {}
