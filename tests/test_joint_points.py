from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_points import points, summarize, verify_game  # noqa: E402


def test_terminal_sources_count_city_site_once():
    board = SimpleNamespace(player_city_count=lambda _: 2, player_settlement_count=lambda _: 1)
    state = SimpleNamespace(board=board, longest_road_player='red', largest_army_player='blue',
                            compute_vp=lambda _: 9, compute_public_vp=lambda _: 7)
    assert points(state,'red') == dict(sites=3, upgrades=2, cards=2, road=2, army=0)
    state.compute_public_vp = lambda _: 8
    with pytest.raises(ValueError, match='terminal'):
        points(state,'blue')


def test_all_rotations_count_each_board_once():
    games = [dict(seed=s, rotation=i,
                  scores=[dict(sites=3, upgrades=s if j==i else 1, cards=0, road=0, army=0)
                          for j in range(4)]) for s in (1,3) for i in range(4)]
    summary = summarize(games)
    assert summary['total']['delta'] == 1
    assert summary['upgrades']['board_normal_ci95'] == pytest.approx([-.96, 2.96])
    with pytest.raises(ValueError, match='rotations'):
        summarize(games[:-1])


def test_trace_and_score_checks():
    row = dict(seed=1, rotation=0, candidate_position=0, winner_position=0, candidate_won=True,
               seats=list('abcd'), turn_order=list('rgby'), vp=[10,5,4,3], truncated=False,
               actions=300,turns=74, action_trace_sha256='hash', candidate_builds_and_trades={'settlements':1},
               plugin_diagnostics={str(i):dict(errors=0,native_fallbacks=0,replay_mismatches=0)
                                   for i in range(1,4)},
               **{k:[0]*4 for k in ('defaults','fallbacks','reply_fallbacks','bridge_errors','rejected')})
    scores = [dict(sites=3,upgrades=2,cards=1,road=2,army=2),dict(sites=5),dict(sites=4),dict(sites=3)]
    verify_game(row,row,scores)
    with pytest.raises(ValueError, match='trace'):
        verify_game(row,dict(row,action_trace_sha256='different'),scores)
    scores[0]['cards'] = 0
    with pytest.raises(ValueError, match='score'):
        verify_game(row,row,scores)
