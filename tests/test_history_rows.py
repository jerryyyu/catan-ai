"""Public turn summaries (scripts/history_rows.py): no hidden information, no future, the same from play and recording."""
import gzip
import json
from pathlib import Path
import random
import sys

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import history_rows as hr  # noqa: E402
from catan_ai.engine import RESOURCES, Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402


def played(seed, steps=900, public_discards=False):
    """A random legal game with offers; yields the live game before every decision."""
    import joint_pv as jp
    game, rng = Game.new(list('abcd'), seed, public_discards=public_discards), random.Random(seed)
    for _ in range(steps):
        if game.winner is not None:
            return
        yield game
        seat = game.current
        view = Observation.from_game(game, seat)
        acts = view.legal_actions(seat)
        busy = [a for a in acts if a['type'] != 'end_turn']
        action = rng.choice(busy if busy and rng.random() < .8 else acts)
        trades = [a for a in jp.options(view, seat).values() if a['type'] == 'offer_trade']
        if trades and rng.random() < .3:
            action = rng.choice(trades)
        game.apply(seat, action)


def summaries(game):
    return [hr.turns(Observation.from_game(game, s).events, game.turn) for s in range(4)]


@pytest.mark.parametrize('public_discards', [False, True])
def test_all_four_seats_get_the_same_history(public_discards):
    """What one seat privately knows (its stolen cards, its discards, its purchases) must not change the summary."""
    kinds = set()
    for seed in range(6):
        for game in played(seed, public_discards=public_discards):
            last = game
        kinds |= {e['public']['action']['type'] for e in last.events}
        a, *rest = summaries(last)
        assert len(a) == min(last.turn, hr.MAX_TURNS) and all(np.array_equal(a, b) for b in rest)
    assert {'steal', 'discard', 'buy_development', 'play_development', 'accept_trade', 'bank_trade'} <= kinds


def test_redealing_hidden_cards_changes_nothing():
    from test_joint_pv import scramble
    rng, changed = random.Random(3), 0
    for game in played(4):
        seat = game.current
        other = game.clone(copy_events=True)
        scramble(other, seat, rng)
        changed += any(other.players[s].resources != game.players[s].resources for s in range(4))
        assert np.array_equal(hr.turns(Observation.from_game(game, seat).events, game.turn),
                              hr.turns(Observation.from_game(other, seat).events, other.turn))
    assert changed > 100


def test_private_event_fields_are_never_read():
    """The same game with every steal's, discard's and purchase's card replaced gives the same summary."""
    for game in played(8):
        last = game
    events = [dict(e) for e in Observation.from_game(last, 0).events]
    touched = 0
    for e in events:
        if e['action']['type'] in ('steal', 'discard'):
            e['resource_deltas'] = [{'ore': 7}, {'wool': -7}, {}, {'brick': 3}]
            e['action'] = {**e['action'], 'resource': 'ore'}
            touched += 1
        if 'drawn_card' in e:
            e['drawn_card'] = 'victory_point'
            touched += 1
    assert touched > 5
    assert np.array_equal(hr.turns(events, last.turn), hr.turns(Observation.from_game(last, 1).events, last.turn))


def test_the_turn_in_progress_and_later_turns_are_invisible(monkeypatch):
    monkeypatch.setattr(hr, 'MAX_TURNS', 10 ** 6)
    history = {}
    for game in played(5):
        now = game.turn
        rows = summaries(game)[game.current]
        assert np.array_equal(history.setdefault(now, rows), rows)   # fixed for the whole turn
        last = game
    full = hr.turns(Observation.from_game(last, 0).events, last.turn)
    for now, rows in history.items():
        assert np.array_equal(rows, full[:now])


def test_counts_match_the_engine(monkeypatch):
    monkeypatch.setattr(hr, 'MAX_TURNS', 10 ** 6)
    for game in played(11):
        last = game
    rows = hr.turns(Observation.from_game(last, 0).events, last.turn).astype(int)
    done = [e['public'] for e in last.events if e['public']['turn'] < last.turn]
    for s in range(4):
        block = rows[:, hr.SEAT * s:hr.SEAT * (s + 1)]
        mine = [e for e in done if e['seat'] == s]
        for kind, col in (('build_road', hr.ROAD), ('build_city', hr.CITY), ('buy_development', hr.BOUGHT),
                          ('offer_trade', hr.OFFERS), ('reject_trade', hr.REJECTS), ('steal', hr.STOLE),
                          ('discard', hr.DISCARDED)):
            assert block[:, col].sum() == sum(e['action']['type'] == kind for e in mine), kind
        got = np.array([sum(max(e['resource_deltas'][s].get(r.value, 0), 0) for e in done if e['action']['type'] == 'roll')
                        for r in RESOURCES])
        assert (block[:, hr.PRODUCED:hr.PRODUCED + 5].sum(0) >= got).all()
        assert block[-1, hr.HAND] == next(e['counts'][s] for e in reversed(done) if e['action']['type'] != 'end_turn')
    assert (rows[:, hr.DICE:].sum(1) == 1).all()


def test_a_long_game_keeps_its_latest_turns(monkeypatch):
    for game in played(5):
        last = game
    events = Observation.from_game(last, 0).events
    monkeypatch.setattr(hr, 'MAX_TURNS', 10 ** 6)
    full = hr.turns(events, last.turn)
    monkeypatch.setattr(hr, 'MAX_TURNS', 12)
    assert last.turn > 12 and np.array_equal(hr.turns(events, last.turn), full[-12:])


def test_summary_numbers_mean_what_they_say(monkeypatch):
    """Checked against a plain recount of the public events, for the observing seat and one opponent."""
    monkeypatch.setattr(hr, 'MAX_TURNS', 10 ** 6)
    from scripts.r20_closer_dc import held_ages
    at = {name: i for i, name in enumerate(hr.SUMMARY)}
    assert len(at) == hr.N_SUMMARY
    compared = answers = 0
    for seed in range(8):
        for game in played(seed):
            last = game
        view = Observation.from_game(last, 1)
        done = [e for e in view.events if e['turn'] < last.turn]
        rows = hr.rotate(hr.turns(view.events, last.turn), 1)
        players = hr.summarize(rows[None], np.ones((1, len(rows)), bool))
        for k in (0, 2):
            s, got = (1 + k) % 4, players[0, k]

            def count(kind, first=0, s=s, done=done):
                return sum(e['action']['type'] == kind and e['seat'] == s and e['turn'] >= first for e in done)
            assert got[at['offers']] == count('offer_trade') and got[at['offers lately']] == count('offer_trade', last.turn - 8)
            assert got[at['refusals']] == count('reject_trade') and got[at['robberies made']] == count('steal')
            assert got[at['times robbed']] == sum(e['action'].get('victim') == s for e in done if e['action']['type'] == 'steal')
            assert got[at['discards']] == count('discard')
            asked = sum(e['action']['receive'].get('ore', 0) for e in done
                        if e['action']['type'] == 'offer_trade' and e['seat'] == s and e['turn'] >= last.turn - 8)
            assert got[at['asked for ore lately']] == asked
            refused, offer = 0, None
            for e in done:
                if e['action']['type'] == 'offer_trade':
                    offer = e['action']
                if e['action']['type'] == 'reject_trade' and e['seat'] == s and e['turn'] >= last.turn - 8:
                    refused += offer['receive'].get('wool', 0)
            assert got[at['refused to give wool lately']] == refused
            answers += refused
            held = count('buy_development') - count('play_development')
            assert got[at['development cards held']] == held
            if s != 1 and held and not any(e['turn'] == last.turn and e['seat'] == s for e in view.events):
                oldest = held_ages(view)[s][0]   # the seat's own completed turns since the purchase
                assert abs(got[at['own turns the oldest is held']] - oldest) <= 1
                compared += 1
    assert compared >= 2 and answers


def test_the_control_reads_another_game_at_the_same_turn(tmp_path):
    length = np.r_[np.arange(40, 160), 400]
    np.savez(tmp_path / 'g.npz', game=np.arange(len(length)) + 7, length=length,
             rows=np.zeros((length.sum(), hr.WIDTH), np.uint8), source='x', version=hr.VERSION)
    store = hr.Store([tmp_path / 'g.npz'])
    games = np.repeat(np.arange(len(length)) + 7, 3)
    turns = np.stack([length * 0, length // 2, length], 1).reshape(-1)   # the longest game's last turn has no equal
    other, at = store.strangers(games, turns, 91)
    assert (other != games).all() and (at <= length[other - 7]).all() and (at == turns)[:-1].mean() > .8
    assert at[-1] < 400 and (at == turns)[turns <= 100].all()
    assert all(np.array_equal(a, b) for a, b in zip((other, at), store.strangers(games, turns, 91)))
    rows, mask = store.batch(games, turns, games % 4)
    assert np.array_equal(mask.sum(1), np.minimum(turns, hr.MAX_TURNS))


def test_a_batch_equals_one_decision_at_a_time(tmp_path):
    rng = np.random.default_rng(0)
    length = np.array([5, 120, 30])
    np.savez(tmp_path / 'g.npz', game=np.arange(3), length=length, source='x', version=hr.VERSION,
             rows=rng.integers(0, 9, (length.sum(), hr.WIDTH)).astype(np.uint8))
    store = hr.Store([tmp_path / 'g.npz'])
    games, seats = rng.integers(0, 3, 40), rng.integers(0, 4, 40)
    turns = rng.integers(0, length[games] + 1)
    want = hr.pad(np, [store.rows(*q) for q in zip(games, turns, seats)])
    assert all(np.array_equal(a, b) for a, b in zip(store.batch(games, turns, seats), want))


def test_rotation_puts_the_seat_first_in_turn_order():
    rows = np.arange(hr.WIDTH)[None]
    out = hr.rotate(rows, 2)[0]
    assert [out[hr.SEAT * k] // hr.SEAT for k in range(4)] == [2, 3, 0, 1]
    assert np.array_equal(out[hr.DICE:], rows[0, hr.DICE:]) and np.array_equal(hr.rotate(rows, 0), rows)


def test_a_recording_gives_what_the_seat_saw_while_playing(tmp_path):
    """OpenHex: at every decision of a re-played game, ``view.events`` and the recording's store agree."""
    pytest.importorskip('torch')
    replays = Path.home() / 'catan-rank/runs/value-data-r20-500k-mini/test-0000.replays.jsonl.gz'
    if not replays.exists():
        pytest.skip('needs a recorded game')
    from scripts import replay_table
    from tools.openhex.counting import reader
    with gzip.open(replays, 'rt') as f:
        replay = json.loads(next(f))
    table = replay_table.open_table(replay)
    board = table.static_board()['board']
    reads = {c: reader(table.client(c).get_events, table.colors, board, c) for c in table.colors}
    np.savez(tmp_path / 'g.npz', game=np.array([replay['seed']]), length=np.array([len(hr.game_turns(replay))]),
             rows=hr.game_turns(replay), source='x', version=hr.VERSION)
    store, checked = hr.Store([tmp_path / 'g.npz']), 0
    for i, entry in enumerate(replay['actionLog']):
        if i % 25 == 0:
            for seat, c in enumerate(table.colors):
                events = reads[c]().events
                now = max((e['turn'] for e in events), default=0)
                live = hr.rotate(hr.turns(events, now), seat)
                assert np.array_equal(live, store.rows(replay['seed'], now, seat))
                checked += 1
        replay_table.step(table, entry)
    replay_table.finish(table, replay)
    assert checked > 100
