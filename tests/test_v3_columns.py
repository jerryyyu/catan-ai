"""scripts/v3_columns.py: v3 rows rebuilt from the stored float16 v2 row plus PR #534's 19 context integers are
bit-identical to ``encoding_v3.extend`` of the full-precision v2 row with ``encoding_v3.context(view)`` (what
``value_rows_v3`` writes), on real end-of-turn positions; also inside ``value_arms --stream`` for a v3 arm."""
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
np = pytest.importorskip('numpy')
pytest.importorskip('scripts.encoding_v3')

HISTORY_CARDS = ('monopoly', 'year_of_plenty', 'road_building')
DEV_CARDS = ('victory_point', 'knight', 'monopoly', 'year_of_plenty', 'road_building')


def public_context(view):
    """PR #534's ``onpolicy_rows.public_context`` (claude/gen500k-search-rec @bc884ff), verbatim: the oracle for
    the producer's ``ctx`` columns until that PR is on main."""
    seat = view.seat
    played = [[0, 0, 0] for _ in range(4)]
    for event in view.events:
        action = event.get('action') or {}
        if action.get('type') == 'play_development' and action.get('card') in HISTORY_CARDS:
            played[(event['seat'] - seat) & 3][HISTORY_CARDS.index(action['card'])] += 1
    me = view.players[seat]
    bought = [0] * 5
    for card, turn in zip(me.development or (), me.development_turns or ()):
        if turn == view.turn:
            bought[DEV_CARDS.index(card)] += 1
    return [*(n for p in played for n in p), *bought, int(bool(view.played_development)), int(view.free_roads)]


def _positions(seed, games=4):
    """(full-precision v2 row, view) at end-of-turn-like states of real heuristic self-play: actions phase, dice
    rolled, no pending offer (the producer's end_turn handoff)."""
    from catan_ai.bots import HeuristicBot
    from catan_ai.encoding import encode_world
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = []
    for g in range(games):
        game = Game.new(['a', 'b', 'c', 'd'], seed + g)
        bots = [HeuristicBot(random.Random(seed * 10 + g * 4 + s)) for s in range(4)]
        for _ in range(1500):
            if game.winner is not None:
                break
            seat = game.current
            view = Observation.for_policy(game, seat, bots[seat])
            if (game.phase == 'actions' and view.rolled is not None and view.trade_offer is None
                    and view.pending_setup_vertex is None):
                out.append((np.asarray(encode_world(game, seat), np.float64), view))
            game.apply(seat, bots[seat].choose(view, seat))
    return out


def test_v3_rows_from_context_columns_are_bit_identical_to_encoding_v3():
    from scripts import encoding_v3
    from scripts import v3_columns
    pos = _positions(31)
    assert len(pos) > 200
    x2 = np.asarray([p[0] for p in pos])
    ref = np.asarray([np.asarray(encoding_v3.extend([x], encoding_v3.context(v))[0], np.float64) for x, v in pos])
    ref16 = ref.astype(np.float16)
    ctx = np.asarray([public_context(v) for _, v in pos], np.uint8)
    got = v3_columns.extend_columns(x2.astype(np.float16), ctx)
    assert got.shape == (len(pos), 1797) and got.dtype == np.float16
    assert np.array_equal(got.view(np.uint16), ref16.view(np.uint16))
    assert np.array_equal(v3_columns.extend_grouped(x2.astype(np.float16), ctx).view(np.uint16), ref16.view(np.uint16))
    assert len(np.unique(ctx, axis=0)) > 1                       # several contexts exercised
    assert (ctx[:, 12:17].sum(1) > 0).any() or (ctx[:, 17] > 0).any()   # some bought / played this turn


def test_vectorized_contexts_equal_the_per_context_reference_on_random_contexts():
    from scripts import v3_columns
    x2 = np.asarray([p[0] for p in _positions(57, games=2)]).astype(np.float16)
    rng = np.random.default_rng(3)
    ctx = np.zeros((len(x2), 19), np.uint8)
    ctx[:, :12] = rng.integers(0, 3, (len(x2), 12))
    ctx[:, 12:17] = rng.integers(0, 2, (len(x2), 5))
    ctx[:, 17] = rng.integers(0, 2, len(x2))
    ctx[:, 18] = rng.integers(0, 3, len(x2))
    a, b = v3_columns.extend_columns(x2, ctx, chunk=37), v3_columns.extend_grouped(x2, ctx)   # chunked too
    assert len(np.unique(ctx, axis=0)) > len(x2) // 2
    assert np.array_equal(a.view(np.uint16), b.view(np.uint16))


def test_bad_context_refuses():
    from scripts import v3_columns
    with pytest.raises(ValueError):
        v3_columns.extend_columns(np.zeros((2, 1324), np.float16), np.zeros((2, 18), np.uint8))
    with pytest.raises(ValueError):
        v3_columns.extend_columns(np.zeros((2, 1324), np.float32), np.zeros((2, 19), np.uint8))


def test_a_v3_arm_streams_producer_rows_and_warm_starts_from_v3_init(tmp_path):
    torch = pytest.importorskip('torch')
    import importlib.util
    import json
    from scripts import row_stream as rs
    from scripts import v3_columns
    from scripts import value_arms as va
    from scripts import value_stream as vs
    spec = importlib.util.spec_from_file_location('tvs', ROOT / 'tests' / 'test_value_stream.py')
    tvs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tvs)
    cfg, path = tvs._synth_cfg(tmp_path, roots=(('a', ('ultra', 'mini')),))
    cfg['arms'] = {'s': {'data': ['a'], 'encoder': 'v3'}}
    cfg['common']['epochs'] = 1
    path.write_text(json.dumps(cfg))
    root = rs.bind_roots(cfg, '/', ['a'], {})['a']
    arrays = rs.read_shard(root, root.shards('train')[0], 'train')
    view = vs.row_view({'encoder': 'v3'})(arrays)
    assert view.shape[1] == 1797 and np.array_equal(view, v3_columns.extend_columns(arrays['x'], arrays['ctx']))
    out = tvs._run(path, tmp_path / 'init', '--require-all-rows', '--view-workers', '2')
    saved = torch.load(tmp_path / 'init' / 's.pt', weights_only=False)
    assert saved['encoder'] == 'v3' and all(c['exactly_once'] for c in out['stream']['coverage'])
    warm = json.loads(json.dumps(cfg))
    warm['init'] = {'arm': 's', 'declaration': str(path), 'pt': str(tmp_path / 'init' / 's.pt'),
                    'pt_sha256': rs.sha256_file(tmp_path / 'init' / 's.pt')}
    warm['arms'] = {'w': {'data': ['a'], 'encoder': 'v3', 'init_from': 'init'}}
    wpath = tmp_path / 'warm.json'
    wpath.write_text(json.dumps(warm))
    va.main(['--config', str(wpath), '--arm', 'w', '--runs', '/', '--out', str(tmp_path / 'warm'), '--device', 'cpu',
             '--stream', '--require-all-rows', '--epochs', '1'])
    w = torch.load(tmp_path / 'warm' / 'w.pt', weights_only=False)
    assert w['encoder'] == 'v3' and w['init_from_sha256'] == warm['init']['pt_sha256']
    assert torch.equal(w['mean'], saved['mean']) and torch.equal(w['sd'], saved['sd'])   # init's standardization


def test_search_head_on_a_v3_trunk_rebuilds_v3_afterstates_from_record_contexts(tmp_path):
    pytest.importorskip('torch')
    import json
    from scripts import search_head as sh
    from tests import stream_synth
    from scripts import value_arms as va
    dirs, decl = stream_synth.write_root(tmp_path / 'runs', 'gen', train_games=9, test_games=3, shard_games=3,
                                         rows_per_game=8, seed=5, lo=7000,
                                         search={'decisions_per_game': 3, 'plans_per_decision': 4, 'v3': True})
    cfg = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())
    cfg['roots'] = {'gen': {'shards': str(dirs[0]), 'declaration': str(decl)}}
    cfg['selection'] = ['gen']
    cfg['common'].update(validation_games=3, batch=16, epochs=1)
    cfg['arms'] = {'v': {'data': ['gen'], 'encoder': 'v3'}}
    (tmp_path / 'v.json').write_text(json.dumps(cfg))
    va.main(['--config', str(tmp_path / 'v.json'), '--arm', 'v', '--runs', '/', '--out', str(tmp_path / 'value'),
             '--device', 'cpu', '--stream', '--require-all-rows'])
    trunk = sh.Trunk(__import__('torch'), tmp_path / 'value', 'cpu')
    a = sh.read_search_shard(sh.SearchRoot(dirs[0]), (0, 'train-0000'), 'train', with_lines=True)
    rows = trunk.rows(a)
    from scripts import encoding_v3
    ctx = encoding_v3.Context(**{k: sh._tuples(v) for k, v in stream_synth.V3_CONTEXT.items()})
    ref = np.asarray(encoding_v3.extend(a['x'], ctx), np.float64).astype(np.float16)
    assert trunk.encoder == 'v3' and np.array_equal(rows.view(np.uint16), ref.view(np.uint16))
    (tmp_path / 'h.json').write_text(json.dumps({'arms': {'h': {'trunk': 'frozen', 'recipe': {
        'epochs': 1, 'validation_games': 3, 'decisions_per_step': 4}}}}))
    out = sh.main(['--config', str(tmp_path / 'h.json'), '--arm', 'h', '--search-records', str(dirs[0]),
                   '--trunk-run', str(tmp_path / 'value'), '--out', str(tmp_path / 'head'), '--device', 'cpu'])
    assert out['trunk']['encoder'] == 'v3' and out['coverage'][0]['decisions'] == 6 * 3
