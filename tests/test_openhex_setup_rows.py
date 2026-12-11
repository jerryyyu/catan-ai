"""OpenHex setup rows (scripts/openhex_setup_rows.py; experiments/openhex-setup-rows-v1.json): P1-encoded setup
afterstates with the right labels on the fixture replays, the shared game split with openhex-rows-v1, and the shards.

Everything that folds skips when ``runs/external/openhex`` is absent (``scripts/openhex_build.py``); the shard
tests also need NumPy.
"""
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / 'scripts'):
    sys.path.insert(0, str(p))

from tools.openhex.client import REFERENCE  # noqa: E402
import openhex_replay_rows as ohr  # noqa: E402
import openhex_setup_rows as ohs  # noqa: E402

HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
needs_reference = pytest.mark.skipif(not HAVE_REFERENCE, reason='runs/external/openhex absent (scripts/openhex_build.py)')
ARCHIVE = ROOT / 'tests' / 'fixtures' / 'openhex' / 'archive'
IDS = sorted(p.stem for p in (ARCHIVE / 'replays').glob('*.json'))
DECL = json.loads((ROOT / 'experiments' / 'openhex-setup-rows-v1.json').read_text())
SIBLING = json.loads((ROOT / 'experiments' / 'openhex-rows-v1.json').read_text())


def replay(gid):
    return json.loads((ARCHIVE / 'replays' / f'{gid}.json').read_text())


def setup_events(rep):
    return [e for e in rep['events'] if e['type'] == 'setupSettlementPlaced']


# ------------------------------------------------------------------------------------------------- declaration / split
def test_declaration_selects_and_splits_the_openhex_rows_v1_games():
    ohs.check_same_games(DECL)
    assert DECL['split'] == SIBLING['split'] and DECL['openhex'] == SIBLING['openhex']
    assert DECL['openhex']['mode'] == '4p' and DECL['openhex']['config']['numPlayers'] == 4  # 1v1 excluded


@pytest.mark.parametrize('field', ['split', 'openhex', 'roots'])
def test_a_declaration_that_drifts_from_openhex_rows_v1_is_refused(field):
    cfg = json.loads(json.dumps(DECL))
    if field == 'split':
        cfg['split']['test'][1] += 1
    elif field == 'openhex':
        cfg['openhex']['test_first_byte_below'] += 1
    else:
        cfg['roots'][0]['test_ids_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        ohs.check_same_games(cfg)


def test_split_is_by_game_and_test_games_never_train():
    sel = ohr.select(ARCHIVE, DECL)
    assert set(sel['train']).isdisjoint(sel['test']) and sorted(sel['train'] + sel['test']) == sorted(IDS)
    thr = DECL['openhex']['test_first_byte_below']
    assert all(ohr.is_test(g, thr) for g in sel['test']) and not any(ohr.is_test(g, thr) for g in sel['train'])
    lo, n = sel['split']['train']
    assert sel['split']['test'][0] == lo + n         # test indices follow train indices: no index is in both blocks


# ------------------------------------------------------------------------------------------------- rows
@needs_reference
@pytest.mark.parametrize('gid', IDS)
def test_rows_are_the_logged_setup_settlements_with_winner_labels(gid):
    rep = replay(gid)
    rows, stats = ohs.game_rows(rep)
    logged = setup_events(rep)
    assert len(rows) == len(logged) == stats['setup_rows']
    winner = next(p['color'] for p in rep['players'] if p['botId'] == rep['winnerBotId'])
    for (_k, _seat, color, x, y, _r), e in zip(rows, logged):
        assert color == e['player'] and len(x) == 1324
        assert y == int(color == winner)
    assert sum(r[4] for r in rows) == 2
    assert all(n >= 2 for n in stats['legal'])


@needs_reference
def test_a_seat_leaving_during_setup_keeps_its_placed_rows():
    gid = next(g for g in IDS if len(setup_events(replay(g))) < 8)
    rows, stats = ohs.game_rows(replay(gid))
    assert len(rows) == 7 and stats['left_seat_rows_skipped'] == 1


@needs_reference
@pytest.mark.parametrize('gid', IDS)
def test_chosen_afterstate_is_the_p1_served_row_and_equals_the_logged_afterstate(gid):
    """The kept row is exactly what PlacementValuePlanner scores for the logged vertex, and equals the encoding of the
    real post-placement state (reconstructed for the setup road): P1's encoding of what actually happened."""
    from catan_ai.encoding import encode
    from catan_ai.value_arms_serving import setup_afterstates
    from tools.openhex.board import cube
    from tools.openhex.state import reconstruct
    rep = replay(gid)
    post, placing = [], [None]

    def on_action(state, action, event):
        from openhex.json_codec import to_json  # importable once the fold has loaded the pinned reference
        if placing[0] is not None:
            post.append((placing[0], to_json(state)))
            placing[0] = None
        if action.type == 'placeInitialSettlement':
            placing[0] = action.player.value

    ohr.fold(rep, on_action=on_action)
    snaps, _ = ohs.setup_snapshots(rep)
    board, bot = ohr.static_board(rep), ohs.served_setup_bot()
    for (_k, state_json, color, vertex, _r), (color2, after) in zip(snaps, post):
        seat, x, n, hit = ohs.setup_row(state_json, color, vertex, board, bot)
        _, obs, ctx = reconstruct(ohr.seat_view(state_json, color), color, board, decision='setup_settlement')
        legal, rows = setup_afterstates(bot, obs, ctx['seat'])
        assert legal[hit]['vertex'] == ctx['board_map'].vertex_to_engine[cube(vertex)] and rows[hit] == x
        _, obs2, _ = reconstruct(ohr.seat_view(after, color2), color2, board, decision='setup_road')
        assert color2 == color and list(encode(obs2, bot._world(obs2))) == list(x)


@needs_reference
def test_rows_see_only_the_seat_view():
    """Scrambling opponents' hands (second-round grants) leaves every row unchanged."""
    rep = replay(IDS[1])
    snaps, _ = ohs.setup_snapshots(rep)
    board, bot = ohr.static_board(rep), ohs.served_setup_bot()
    k, state_json, color, vertex, _ = snaps[-1]
    base = ohs.setup_row(state_json, color, vertex, board, bot)[1]
    scrambled = json.loads(json.dumps(state_json))
    others = [p for p in scrambled['players'] if p['color'] != color]
    cards = [r for p in others for r, n in sorted(p['hand'].items()) for _ in range(n)]
    sizes = [sum(p['hand'].values()) for p in others]
    random.Random(0).shuffle(cards)                      # same totals per resource and per hand, cards redealt
    for p, n in zip(others, sizes):
        dealt, cards = cards[:n], cards[n:]
        p['hand'] = {r: dealt.count(r) for r in ('wood', 'brick', 'sheep', 'wheat', 'ore')}
    assert [p['hand'] for p in others] != [p['hand'] for p in state_json['players'] if p['color'] != color]
    assert ohs.setup_row(scrambled, color, vertex, board, bot)[1] == base


@needs_reference
def test_an_illegal_logged_vertex_is_refused():
    rep = replay(IDS[1])
    snaps, _ = ohs.setup_snapshots(rep)
    board, bot = ohr.static_board(rep), ohs.served_setup_bot()
    _, state_json, color, _, _ = snaps[1]
    taken = snaps[0][3]                                  # the first seat's settlement: occupied, so not legal
    with pytest.raises(ohr.FoldError):
        ohs.setup_row(state_json, color, taken, board, bot)


@needs_reference
def test_shards_hold_the_setup_rows_split_by_game(tmp_path):
    np = pytest.importorskip('numpy')
    cfg = json.loads(json.dumps(DECL))
    sel = ohr.select(ARCHIVE, cfg)
    cfg['roots'][0].update(games=len(sel['ids']), game_ids_sha256=sel['game_ids_sha256'],
                           test_ids_sha256=sel['test_ids_sha256'])
    cfg['split'], cfg['shard_games'] = sel['split'], 2
    done = ohs.run(ARCHIVE, cfg, tmp_path / 'out', workers=1, limit_ids=sel['ids'], log=lambda *_: None)
    assert done['skipped_games'] == {} and done['config'] == cfg
    total = sum(len(setup_events(replay(g))) for g in IDS)
    assert sum(done['rows'].values()) == total
    games = {}
    for split, (lo, n) in cfg['split'].items():
        for f in sorted((tmp_path / 'out').glob(f'{split}-*.npz')):
            d = np.load(f)
            assert d['x'].shape[1] == 1324 and set(d['turn'].tolist()) <= set(range(8))
            assert ((d['game'] >= lo) & (d['game'] < lo + n)).all()
            games[split] = games.get(split, set()) | set(d['game'].tolist())
    assert not (games.get('train', set()) & games.get('test', set()))


# ------------------------------------------------------------------------------------------------- round column / gate
@needs_reference
@pytest.mark.parametrize('gid', IDS)
def test_setup_round_is_openhex_setup_round_and_matches_the_order(gid):
    rows, _ = ohs.game_rows(replay(gid))
    colors = [r[2] for r in rows]
    assert [r[5] for r in rows] == [1 + colors[:k].count(c) for k, c in enumerate(colors)]
    if len(rows) == 8:
        assert [r[5] for r in rows] == [1] * 4 + [2] * 4


def fixture_cfg():
    cfg = json.loads(json.dumps(DECL))
    sel = ohr.select(ARCHIVE, cfg)
    cfg['roots'][0].update(games=len(sel['ids']), game_ids_sha256=sel['game_ids_sha256'],
                           test_ids_sha256=sel['test_ids_sha256'])
    cfg['split'], cfg['shard_games'] = sel['split'], 2
    return cfg, sel


@needs_reference
def test_loader_carries_setup_round_aligned_through_subsampling(tmp_path):
    np = pytest.importorskip('numpy')
    import arch_bakeoff as ab
    from train_value_v2 import shards
    cfg, sel = fixture_cfg()
    ohs.run(ARCHIVE, cfg, tmp_path / 'r', workers=1, limit_ids=sel['ids'], log=lambda *_: None)
    for split in cfg['split']:
        plain = shards(tmp_path / 'r', split)
        assert 'setup_round' not in plain                    # other callers see the same arrays as before
        d = shards(tmp_path / 'r', split, ('setup_round',))
        assert len(d['setup_round']) == len(d['y']) and set(d['setup_round'].tolist()) <= {1, 2}
        sub = ab.subsample(d, max(1, len(d['y']) // 2), 0)
        keep = [int(np.flatnonzero((d['x'] == row).all(axis=1) & (d['game'] == g))[0])
                for row, g in zip(sub['x'], sub['game'])]
        assert sub['setup_round'].tolist() == d['setup_round'][keep].tolist()
    with pytest.raises(ValueError):
        shards(tmp_path / 'r', 'train', ('no_such_column',))


@needs_reference
def test_gate_runs_on_converter_shards_and_publishes_its_receipt(tmp_path, monkeypatch):
    """Converter shards -> placement_oh_gate.main -> receipt (tiny untrained nets stand in for P1 and the arm)."""
    pytest.importorskip('numpy')
    torch = pytest.importorskip('torch')
    import arch_bakeoff as ab
    import placement_oh_gate as gate
    import value_arms as va
    data_cfg, sel = fixture_cfg()
    runs = tmp_path / 'runs'
    ohs.run(ARCHIVE, data_cfg, runs / 'openhex-setup-rows-v1', workers=1, limit_ids=sel['ids'], log=lambda *_: None)
    exp = tmp_path / 'experiments'
    exp.mkdir()
    (exp / 'openhex-setup-rows-v1.json').write_text(json.dumps(data_cfg))
    monkeypatch.setattr(va, 'ROOT', tmp_path)
    cfg = json.loads((ROOT / 'experiments' / 'placement-oh.json').read_text())
    cfg['roots'] = {'openhex_setup': {**cfg['roots']['openhex_setup'], 'pin': {
        'openhex_commit': cfg['roots']['openhex_setup']['pin']['openhex_commit'],
        'game_ids_sha256': sel['game_ids_sha256'], 'test_ids_sha256': sel['test_ids_sha256']}}}
    cfg['arms'] = {'p1oh_b': cfg['arms']['p1oh_b']}
    cfg['gate']['tests'] = {'openhex_setup': 0.0}
    torch.manual_seed(0)

    def saved(**kw):
        net = ab.make_net(torch, 'tiles', ab.layout())
        return {'arm': 'tiles', 'state': net.state_dict(), 'mean': torch.zeros(1324), 'sd': torch.ones(1324),
                'size': None, **kw}
    (runs / 'placement-value-v1').mkdir()
    ref_path = runs / 'placement-value-v1' / 'p1.pt'
    torch.save(saved(), ref_path)
    cfg['reference'] = {**cfg['reference'], 'pt_sha256': va.sha256(ref_path)}
    cfg_path = tmp_path / 'placement-oh.json'
    cfg_path.write_text(json.dumps(cfg))
    (runs / cfg['out_dir']).mkdir()
    torch.save(saved(value_arm='p1oh_b', config=cfg, smoke=True, init_from_sha256=cfg['reference']['pt_sha256'],
                     train={'openhex_setup': va.root_identity(runs / 'openhex-setup-rows-v1')}),
               runs / cfg['out_dir'] / 'p1oh_b.pt')
    monkeypatch.setattr(gate, 'check_reference', lambda c: c['reference'])
    out = runs / 'gate.json'
    gate.main(['--config', str(cfg_path), '--arm', 'p1oh_b', '--runs', str(runs), '--out', str(out),
               '--device', 'cpu', '--max-rows', '1000000'])
    receipt = json.loads(out.read_text())
    assert receipt['pass'] is None and receipt['smoke'] is True and set(receipt['checks']) == {'openhex_setup_gain'}
    part = receipt['parts_vs_p1']['openhex_setup']
    assert part['rows'] > 0 and part['rows'] == sum(1 for g in sel['test'] for _ in setup_events(replay(g)))
    rounds = receipt['openhex_setup_by_round']
    assert rounds['first_round']['rows'] + rounds['second_round']['rows'] == part['rows']
