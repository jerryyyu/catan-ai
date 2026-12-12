import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_discard_arena as arena  # noqa: E402
from tools.openhex.arena import check_power  # noqa: E402


def test_power_and_opponents():
    cfg = json.loads(arena.SPEC.read_bytes())
    assert check_power(cfg)['joint'] >= .8
    assert sum(cfg['seeds']) <= cfg['integration']['seeds'][0]
    for arm in cfg['matchups']:
        assert arm['opponents'] == ['ours:'+arena.PRODUCTION]*3


def test_only_route_discards(monkeypatch):
    calls = []
    def make(name, seed):
        calls.append((name, seed))
        return SimpleNamespace(choose=lambda obs, seat: dict(type='served'))
    def timed(client, color, seed, game_id, factory):
        assert game_id == 'arena-1-r0-red'
        return SimpleNamespace(policy=factory(123), bridge=SimpleNamespace(diagnostics=[]))
    monkeypatch.setattr(arena, 'make_policy', make)
    monkeypatch.setattr(arena, 'timed_driver', timed)
    monkeypatch.setattr(arena, 'reader', lambda *a, **k: None)
    monkeypatch.setattr(arena, 'load', lambda stem: SimpleNamespace(eval=lambda: None))
    monkeypatch.setattr(arena.JointPolicy, 'choose', lambda *args: dict(type='learned'))
    for enabled in (False, True):
        captured = []
        client = SimpleNamespace(enable_events=lambda captured=captured: captured.append(True))
        bot = arena.driver(client, 'red', 16, None, enabled).policy
        assert captured == ([] if enabled else [True])  # reader is mocked above
        for phase in ('setup_settlement', 'setup_road', 'roll', 'actions', 'free_roads',
                      'discard', 'steal', 'robber', 'trade_response'):
            expected = 'learned' if enabled and phase == 'discard' else 'served'
            assert bot.choose(SimpleNamespace(phase=phase), 0)['type'] == expected
    assert calls == [(arena.PRODUCTION, 123)]*2


@pytest.mark.parametrize('enabled', [True, False])
def test_exact_bundle_calls(enabled):
    record = dict(enabled=enabled, ranked=int(enabled))
    diag = [dict(discard_audit=record), dict(phase='discard', candidate_ms=3),
            dict(phase='roll', candidate_ms=4)]
    assert arena.count_bundles(diag, enabled) == 1
    record['ranked'] += 1
    with pytest.raises(ValueError):
        arena.count_bundles(diag, enabled)
