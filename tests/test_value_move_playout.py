"""value_move_playout: both copies of a position roll the same dice, true hands never reach the judge's row, and every
sampled decision is played on both sides or excluded by name."""
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import event_log_replay as er  # noqa: E402
import value_move_playout as mp  # noqa: E402

REPLAYS = sorted((ROOT / 'tests/fixtures/openhex/archive/replays').glob('*.json'))


def positions(rep):
    """[(turn, seat, simulator copy's v2 root row, own hand)] at every end of turn, and the finished simulator."""
    from catan_ai.engine import Game
    geo = er.Geo(Game.new(list('abcd'), 0).board)
    s, out = er.Sim(rep, geo), []
    for ev in rep['events']:
        if ev['type'] == 'turnEnded':
            p = s.seat[ev['player']]
            out.append({'turn': s.turn, 'seat': p, 'base': np.asarray(er.features(s, p)[:1324], np.float16)})
        s.ev(ev)
        if ev['type'] == 'turnEnded':
            s.endturn()
    return out, s


@pytest.fixture(scope='module')
def replay():
    for path in REPLAYS:
        rep = json.loads(path.read_text())
        kinds = {e['type'] for e in rep['events']}
        if len(rep.get('turnOrder', ())) == 4 and 'gameWon' in kinds and 'playerLeft' not in kinds:
            return {**rep, 'seed': rep.get('seed') or 1}
    pytest.skip('no finished four-seat replay fixture')


def test_dice_do_not_depend_on_steals():
    a, b = mp.Draws(7), mp.Draws(7)
    rolls = []
    for d, steals in ((a, 0), (b, 3)):
        got = []
        for turn in range(20, 26):
            d.turn = turn
            for _ in range(steals):
                d.choice(['brick', 'ore', 'wool'])
            got.append((d.randint(1, 6), d.randint(1, 6)))
        rolls.append(got)
    assert rolls[0] == rolls[1]
    assert len(set(rolls[0])) > 1


def test_every_item_is_paired_or_excluded(replay):
    pos, s = positions(replay)
    assert not s.errs and s.winner is not None
    mid = pos[len(pos) // 2]
    item = {**mid, 'game': replay['seed'], 'a': [], 'b': []}
    last = {**item, 'turn': s.turn, 'seat': s.winner}               # the winning turn has no end; its root differs
    out, lost = mp.play_game((json.dumps(replay), [(0, item), (1, last)], 2, 'heuristic'))
    assert (1, None, 'position not matched') in lost
    idx = [(i, k, side == 'b') for i, k, side, *_ in out]
    why = mp.reconcile([0, 1], 2, idx, lost)
    assert sum(why.values()) == 2
    for k in range(2):                                              # equal plans and equal dice give equal endings
        (ra, xa), (rb, xb) = ((r, x) for i, q, _, r, x in out if i == 0 and q == k)
        assert ra == rb and (xa is None) == (xb is None) and (xa is None or np.array_equal(xa, xb))
    with pytest.raises(ValueError, match='excluded'):
        mp.reconcile([0, 1, 2], 2, idx, lost)                       # item 2's game was never replayed
    with pytest.raises(ValueError, match='not sampled'):
        mp.reconcile([0], 2, idx, lost)


def test_broken_replay_stops(replay):
    events = [e for e in replay['events'] if e['type'] != 'diceRolled' or e is not next(
        x for x in replay['events'] if x['type'] == 'diceRolled' and x['die1'] + x['die2'] != 7)]
    with pytest.raises((ValueError, AttributeError, StopIteration)):
        mp.play_game((json.dumps({**replay, 'events': events}), [], 1, 'heuristic'))
