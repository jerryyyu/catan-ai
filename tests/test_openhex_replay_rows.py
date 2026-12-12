"""OpenHex replay rows (scripts/openhex_replay_rows.py): the fold through the pinned reference engine, the rows the
ladder bridge would see, the hidden-information boundary, the split and the shard format.

Fixtures (``tests/fixtures/openhex/archive``) are three replays copied from the public archive with their index
lines. Everything that folds skips when ``runs/external/openhex`` is absent (``scripts/openhex_build.py``); the
shard tests also need NumPy.
"""
import copy
import hashlib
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

HAVE_REFERENCE = (REFERENCE / 'openhex' / 'engine.py').exists()
pytestmark = pytest.mark.skipif(not HAVE_REFERENCE, reason='runs/external/openhex absent (scripts/openhex_build.py)')
ARCHIVE = ROOT / 'tests' / 'fixtures' / 'openhex' / 'archive'
IDS = sorted(p.stem for p in (ARCHIVE / 'replays').glob('*.json'))
DECL = json.loads((ROOT / 'experiments' / 'openhex-rows-v1.json').read_text())


def replay(gid):
    return json.loads((ARCHIVE / 'replays' / f'{gid}.json').read_text())


def turn_ends(rep):
    return sum(e['type'] == 'turnEnded' for e in rep['events'])


def left_seats(rep):
    return [e['player'] for e in rep['events'] if e['type'] == 'playerLeft']


def fixture_cfg():
    """The declaration with its selection recomputed for the fixture archive (same rule, same keys)."""
    cfg = json.loads(json.dumps(DECL))
    sel = ohr.select(ARCHIVE, cfg)
    cfg['roots'][0].update(games=len(sel['ids']), game_ids_sha256=sel['game_ids_sha256'],
                           test_ids_sha256=sel['test_ids_sha256'])
    cfg['split'] = sel['split']
    cfg['shard_games'] = 2
    return cfg


def test_fixtures_cover_the_hard_events():
    kinds = {e['type'] for g in IDS for e in replay(g)['events']}
    assert {'tradeExecuted', 'devCardBought', 'resourceStolen', 'resourcesDiscarded', 'monopolyPlayed',
            'yearOfPlentyPlayed', 'roadBuildingPlayed', 'knightPlayed', 'longestRoadAwarded', 'playerLeft'} <= kinds
    assert any(e['type'] == 'tradeProposed' and e.get('counterTo') for g in IDS for e in replay(g)['events'])


@pytest.mark.parametrize('gid', IDS)
def test_fold_reproduces_the_log_with_conservation_and_the_winner(gid, monkeypatch):
    rep = replay(gid)
    checked = []
    real = ohr.check_invariants
    monkeypatch.setattr(ohr, 'check_invariants', lambda oh, s: (checked.append(1), real(oh, s)))
    snapshots, final = ohr.fold(rep)          # every emitted event equals the log (FoldError otherwise)
    assert len(checked) >= len(rep['events']) // 4
    winner = {p['color']: p['botId'] for p in rep['players']}[final.winner.value]
    assert winner == rep['winnerBotId']
    assert final.compute_vp(final.winner) >= 10
    assert len(snapshots) == turn_ends(rep)
    for _, state, _ in snapshots:
        for r in ('wood', 'brick', 'sheep', 'wheat', 'ore'):
            assert state['bank'].get(r, 0) + sum(p['hand'].get(r, 0) for p in state['players']) == 19


def test_fold_refuses_a_tampered_log():
    rep = replay(IDS[0])
    k = next(i for i, e in enumerate(rep['events']) if e['type'] == 'resourcesProduced')
    bad = copy.deepcopy(rep)
    color, hand = next(iter(bad['events'][k]['production'].items()))
    hand[next(iter(hand))] += 1
    with pytest.raises(ohr.FoldError, match='engine emitted'):
        ohr.fold(bad)
    bad = copy.deepcopy(rep)
    k = next(i for i, e in enumerate(bad['events']) if e['type'] == 'diceRolled' and e['die1'] + e['die2'] != 7)
    bad['events'][k]['die1'] = 7 - bad['events'][k]['die2']                 # a 7 the log never resolved
    with pytest.raises(ohr.FoldError):
        ohr.fold(bad)


@pytest.mark.parametrize('gid', IDS)
def test_one_row_per_seat_in_play_at_every_turn_end(gid):
    rep = replay(gid)
    rows, stats = ohr.game_rows(rep)
    if not left_seats(rep):
        assert len(rows) == 4 * turn_ends(rep) and stats['left_seat_rows_skipped'] == 0
    else:
        assert len(rows) + stats['left_seat_rows_skipped'] == 4 * turn_ends(rep) and stats['left_seat_rows_skipped'] > 0
    assert all(len(r[3]) == 1324 for r in rows)
    winner = stats['winner']
    assert all(r[4] == int(r[2] == winner) for r in rows)
    order = rep['turnOrder']
    assert all(order[r[1]] == r[2] for r in rows)


def test_rows_see_only_the_seat_view():
    """Scrambling every other seat's hand and development cards (same public counts) in the full state leaves the
    seat's row unchanged; changing the seat's own hand changes it."""
    rep = replay(IDS[0])
    snapshots, _ = ohr.fold(rep)
    board, world_of = ohr.static_board(rep), ohr.served_world()
    rng = random.Random(7)
    resources = ['wood', 'brick', 'sheep', 'wheat', 'ore']
    cards = ['knight', 'victoryPoint', 'roadBuilding', 'yearOfPlenty', 'monopoly']
    checked = 0
    for _turn, state, colors in snapshots[::7]:
        for color in colors:
            base = ohr.seat_row(state, color, board, world_of)
            scrambled = copy.deepcopy(state)
            for p in scrambled['players']:
                if p['color'] == color:
                    continue
                n, m = sum(p['hand'].values()), sum(p['devCards'].values())
                hand = {}
                for _ in range(n):
                    r = rng.choice(resources)
                    hand[r] = hand.get(r, 0) + 1
                p['hand'] = hand
                p['devCards'] = {}
                for _ in range(m):
                    c = rng.choice(cards)
                    p['devCards'][c] = p['devCards'].get(c, 0) + 1
                p['devCardsBoughtThisTurn'] = dict(p['devCards'])
            assert ohr.seat_row(scrambled, color, board, world_of) == base
            assert 'handSize' in next(p for p in ohr.seat_view(state, color)['players'] if p['color'] != color)
            checked += 1
    assert checked >= 8
    _turn, state, colors = next((s for s in snapshots if any(
        sum(p['hand'].values()) for p in s[1]['players'] if p['color'] == s[2][0])), snapshots[-1])
    mine = copy.deepcopy(state)
    me = next(p for p in mine['players'] if p['color'] == colors[0])
    other = next(p for p in mine['players'] if p['color'] != colors[0] and sum(p['hand'].values()))
    r = next(k for k, v in me['hand'].items() if v)
    s = next(k for k in resources if k != r)
    me['hand'][r] -= 1
    me['hand'][s] = me['hand'].get(s, 0) + 1
    assert ohr.seat_row(mine, colors[0], board, world_of) != ohr.seat_row(state, colors[0], board, world_of)
    assert other  # an opponent with cards existed in that snapshot


def test_selection_split_and_indices():
    sel = ohr.select(ARCHIVE, DECL)
    thr = DECL['openhex']['test_first_byte_below']
    assert sel['ids'] == sorted(g for g in IDS if not ohr.is_test(g, thr)) + sorted(g for g in IDS if ohr.is_test(g, thr))
    lo = DECL['openhex']['index_offset']
    assert lo == 9_000_000 and sel['split']['train'] == [lo, len(sel['train'])]
    assert sel['split']['test'] == [lo + len(sel['train']), len(sel['test'])]
    assert sel['game_ids_sha256'] == hashlib.sha256('\n'.join(sorted(IDS)).encode()).hexdigest()
    assert any(v.startswith('index status') for v in sel['excluded'].values())   # the aborted fixture line
    with pytest.raises(ValueError, match='differs from the declaration'):
        ohr.check_declaration(DECL, sel)     # the declaration is bound to the full archive, not the fixtures


def test_declaration_binds_the_reference_rule():
    oh = DECL['openhex']
    assert oh['test_first_byte_below'] == 0x26 and oh['mode'] == '4p'
    assert oh['config'] == {'victoryPoints': 10, 'discardLimit': 7, 'numPlayers': 4, 'robberMode': 'normal',
                            'diceMode': 'random', 'maxSettlements': 5, 'maxCities': 4, 'maxRoads': 15}
    lo, n = DECL['split']['train']
    assert DECL['split']['test'][0] == lo + n and lo == 9_000_000
    assert DECL['split']['test'][0] + DECL['split']['test'][1] <= 9_010_000


def test_shards_are_deterministic_and_readable(tmp_path):
    np = pytest.importorskip('numpy')
    from train_value_v2 import DATA_KEYS, shards
    cfg = fixture_cfg()
    a = ohr.run(ARCHIVE, cfg, tmp_path / 'a', workers=1, log=lambda _: None)
    b = ohr.run(ARCHIVE, cfg, tmp_path / 'b', workers=2, log=lambda _: None)
    assert a['arrays_sha256'] == b['arrays_sha256'] and a['shards'] == b['shards']
    assert all(a['config'][k] == cfg[k] for k in DATA_KEYS)
    assert not a['skipped_games'] and a['games'] == len(IDS)
    total = 0
    for split in ('train', 'test'):
        d = shards(tmp_path / 'a', split)
        lo, n = cfg['split'][split]
        assert d['x'].dtype == np.float16 and d['x'].shape[1] == 1324
        assert d['game'].min() >= lo and d['game'].max() < lo + n
        total += len(d['y'])
    expect = sum(4 * turn_ends(replay(g)) for g in IDS) - a['left_seat_rows_skipped']
    assert total == expect == sum(a['rows'].values())
    with pytest.raises(FileExistsError):
        ohr.run(ARCHIVE, cfg, tmp_path / 'a', workers=1, log=lambda _: None)


def test_rows_are_produced_only_on_the_verified_engine_and_admission_binds_it(tmp_path, monkeypatch):
    """Codex HOLD @66e1289: the converter verifies the pinned OpenHex checkout first and records it; OH1 admission
    refuses shards whose dataset digest or producing engine differs from the declaration's pin."""
    pytest.importorskip('numpy')
    import openhex_build
    import value_arms as va
    cfg = fixture_cfg()
    done = ohr.run(ARCHIVE, cfg, tmp_path / 'ok', workers=1, log=lambda _: None)
    assert done['openhex'] == openhex_build.verify() and done['openhex']['commit'] == openhex_build.OPENHEX_COMMIT

    def wrong():
        raise openhex_build.BuildIdentityError('open-hex checkout is at deadbeef')
    monkeypatch.setattr(openhex_build, 'verify', wrong)
    with pytest.raises(openhex_build.BuildIdentityError):
        ohr.run(ARCHIVE, cfg, tmp_path / 'bad', workers=1, log=lambda _: None)
    assert not (tmp_path / 'bad').exists()
    decl = tmp_path / 'rows.json'
    decl.write_text(json.dumps(cfg))
    root = {'shards': str(tmp_path / 'ok'), 'declaration': str(decl),
            'pin': {'arrays_sha256': done['arrays_sha256'], 'openhex_commit': done['openhex']['commit']}}
    va.check_roots({'roots': {'openhex': root}}, '/', ['openhex'])
    for key, bad in (('arrays_sha256', 'stale'), ('openhex_commit', 'deadbeef')):
        with pytest.raises(ValueError, match='pinned'):
            va.check_roots({'roots': {'openhex': {**root, 'pin': {**root['pin'], key: bad}}}}, '/', ['openhex'])


@pytest.mark.parametrize('gid', IDS)
def test_typed_state_copy_matches_reference_replay(gid):
    from tools.openhex.fast_state_copy import fast_engine_type

    rep = replay(gid)
    assert ohr.fold(rep, engine_factory=fast_engine_type()) == ohr.fold(rep)


def test_typed_state_copy_rejects_changed_board_schema(monkeypatch, tmp_path):
    from tools.openhex.client import reference
    from tools.openhex.fast_state_copy import fast_engine_type

    reference()
    from openhex import board

    changed = tmp_path / 'board.py'
    changed.write_text('# changed board schema\n')
    monkeypatch.setattr(board, '__file__', str(changed))
    with pytest.raises(ValueError, match='pinned OpenHex board module'):
        fast_engine_type.__wrapped__()
