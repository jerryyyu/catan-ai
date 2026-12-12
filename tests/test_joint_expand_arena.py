import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_expand_arena as arena  # noqa: E402
from tools.openhex.arena import check_power  # noqa: E402


def test_scope(monkeypatch):
    monkeypatch.setattr(arena.FastPicker, '_expansion', lambda *a: 'margin')
    monkeypatch.setattr(arena.Vote, '_expansion', lambda *a: 'vote')
    events = []
    bot = object.__new__(arena.Scoped)
    bot.read_history = lambda: events
    bot.audit = {"enabled": False}
    pick = arena.Scoped._expansion
    assert pick(bot, None, 0) == 'margin'
    bot.audit['enabled'] = True
    assert pick(bot, None, 0) == 'vote'
    events.append(dict(action=dict(type='offer_trade')))
    assert pick(bot, None, 0) == 'margin'
    events.append(dict(action=dict(type='roll')))
    assert pick(bot, None, 0) == 'vote'


def test_schedule_and_trace_controls(monkeypatch):
    cfg = json.loads(arena.SPEC.read_bytes())
    assert check_power(cfg)['joint'] >= .8
    assert sum(cfg['seeds']) <= cfg['integration']['seeds'][0]
    monkeypatch.setattr(arena, 'healthy', lambda g: True)
    rows = {}
    for m in cfg['matchups']:
        arm = rows[m['name']] = []
        for i in range(4):
            diag = [[] for _ in range(4)]
            diag[i] = [dict(candidate_ms=1), dict(expansion=dict(enabled=m['name']=='vote', eligible=0))]
            arm.append(dict(diagnostics=diag, candidate_position=i, rotation=i, seed=1,
                            action_trace_sha256='a'*64, seats=arena.seat_assignment(
                                [m['candidate'], *m['opponents']], i)))
    assert arena.audit(rows, cfg, (1, 1))['changed'] == 0
    rows['vote'][0]['action_trace_sha256'] = 'b'*64
    with pytest.raises(ValueError, match='unexplained'):
        arena.audit(rows, cfg, (1, 1))
    for arm in rows.values():
        arm[0]['diagnostics'][0][1]['expansion']['eligible'] = 1
    assert arena.audit(rows, cfg, (1, 1))['changed'] == 1
    rows['prior'].pop()
    with pytest.raises(ValueError, match='incomplete'):
        arena.audit(rows, cfg, (1, 1))
