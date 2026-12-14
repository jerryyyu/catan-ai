"""Game review on ladder game 4ac48aee307e46d3 (R14 blue, lost): the flags must match the manual read."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import game_review as gr  # noqa: E402

FIXTURE = Path(__file__).parent / 'fixtures' / 'game_review' / '4ac48aee307e46d3'


@pytest.fixture(scope='module')
def rv():
    return gr.review(gr.load_ladder(FIXTURE))


def flags(rv, kind):
    return [f for f in rv['flags'] if f['kind'] == kind]


def test_geometry_neighbors_are_symmetric():
    geo = gr.Geo(json.loads((FIXTURE / 'board.json').read_text()))
    for h in geo.tiles:
        x, y, z = h
        for v in [(x + 1, y, z + 1), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)]:
            assert h in gr.vertex_hexes(v)
            for n in gr.vertex_neighbors(v):
                assert v in gr.vertex_neighbors(n)
                assert len(set(gr.vertex_hexes(v)) & set(gr.vertex_hexes(n))) == 2


def test_opening_is_a_city_dev_start(rv):
    o = rv['opening']
    assert rv['me'] == 'blue' and not rv['won'] and rv['winner'] == 'orange'
    assert o['archetype'] == 'city/dev'
    assert o['seats']['blue']['pips'] == {'wood': 3, 'brick': 0, 'sheep': 4, 'wheat': 7, 'ore': 7}
    assert {c: s['total'] for c, s in o['seats'].items()} == {'orange': 21, 'white': 20, 'red': 22, 'blue': 21}


def test_execution_matches_manual_read(rv):
    p = rv['plan']
    assert p['dev_bought'] == 8
    assert p['cities'] == 1 and p['first_city_turn'] == 56
    assert p['first_own_turn_holding_3']['ore'] == 52          # ore never >= 3 until turn 52
    assert p['first_own_turn_holding_3']['brick'] is None      # brick-starved
    assert rv['income']['actual'].get('brick', 0) == 0 and rv['income']['expected']['brick'] == 0
    assert any('devs, not cities' in d for d in p['deviations'])


def test_near_city_dev_buys(rv):
    by_turn = {f['turn']: f for f in flags(rv, 'near_city_dev_buy')}
    assert by_turn[20]['hand'] == 'wood1 brick1 sheep2 wheat3 ore2'   # 2 ore + 3 wheat, bought devs
    assert by_turn[20]['detail']['missing'] == 1 and 'ore1' in by_turn[20]['alternative']
    assert by_turn[52]['alternative'] == 'build the city now'        # city affordable, bought a dev


def test_idle_wood(rv):
    wood = [f for f in flags(rv, 'idle_hoard') if f['detail']['resource'] == 'wood']
    assert len(wood) == 1
    turns = wood[0]['detail']['turns']
    assert turns[0] <= 36 and turns[-1] >= 52


def test_lost_largest_army_tie_to_red(rv):
    (f,) = flags(rv, 'lost_largest_army')
    assert f['detail']['holder'] == 'red' and f['detail']['tie'] and f['detail']['ours'] == 4


def test_monopoly_sheep(rv):
    (f,) = flags(rv, 'monopoly_choice')
    assert f['turn'] == 48 and f['did'].startswith('monopoly sheep')
    assert f['detail']['got'] == 16 and f['detail']['options']['sheep']['est_cards'] == 16  # bank complement exact
    assert f['detail']['options']['ore']['est_cards'] <= 2                            # no ore to take
    (skip,) = flags(rv, 'city_skipped')
    assert skip['turn'] == 48 and 'buildSettlement' in skip['did']


def test_render_and_aggregate(rv, tmp_path):
    md = gr.render(rv)
    for section in ('## Verdict', '## Opening', '## Income', '## Plan vs execution', '## Mistake flags', '## Races'):
        assert section in md
    agg = gr.aggregate([rv, rv])
    assert agg['games'] == 2 and agg['by_archetype']['city/dev'] == [2, 0]
    assert 'near_city_dev_buy' in gr.render_aggregate(agg)


def test_cli_writes_reviews(tmp_path):
    assert gr.main(['ladder', str(FIXTURE), '--out', str(tmp_path), '--aggregate']) == 0
    assert (tmp_path / '4ac48aee307e46d3.md').exists() and (tmp_path / 'aggregate.md').exists()
    assert json.loads((tmp_path / '4ac48aee307e46d3.json').read_text())['opening']['archetype'] == 'city/dev'


def test_arena_recorder_feeds_the_same_review(monkeypatch):
    """record_arena wraps our seat's bridge; a fake table replays the fixture's decisions through it."""
    from tools.openhex import arena, client

    rows = [json.loads(line) for line in (FIXTURE / 'decisions.jsonl').open()]
    board = json.loads((FIXTURE / 'board.json').read_text())

    class Bridge:
        def decide(self, state, me, board, **kw):
            return self.replies.pop(0)

    class Seat:
        def __init__(self):
            self.bridge = Bridge()

    class Table:
        colors = ['orange', 'white', 'red', 'blue']

        def __init__(self, seed, max_actions):
            self.seats, self.log = {}, [{'seed': seed}]

        def static_board(self):
            return board

        def play(self):
            ours = self.seats['blue'].bridge
            ours.replies = [r['reply'] for r in rows]
            for r in rows:
                ours.decide(r['state'], 'blue', board, decision=r['decision'])
            return {'winner': 'orange', 'turns': 61}

    monkeypatch.setattr(client, 'LocalTable', Table)
    monkeypatch.setattr(arena, 'make_seat', lambda *a, **k: Seat())
    row = {'seed': 7, 'rotation': 3, 'action_trace_sha256': 'x'}
    rec = gr.record_arena(row, {'candidate': 'ours:p', 'opponents': ['o1', 'o2', 'o3']}, 5000)
    assert rec['me'] == 'blue' and len(rec['decisions']) == len(rows) and rec['fidelity']['match'] is False
    rv = gr.review(rec)
    assert rv['plan']['dev_bought'] == 8 and rv['opening']['archetype'] == 'city/dev'
