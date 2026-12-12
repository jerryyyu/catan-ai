from dataclasses import dataclass
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_opening as op  # noqa: E402


@dataclass
class View:
    phase: str
    seat: int = 0
    setup_index: int = 0
    events: tuple = ()
    actions: tuple = ()


def test_only_settlements_change(monkeypatch):
    original = object()
    base = SimpleNamespace(choose=lambda v, s: original)
    bot = op.Opening(base, None, lambda: (0, ()))
    for phase in ('setup_road', 'roll', 'actions', 'trade_response', 'robber'):
        assert bot.choose(View(phase), 0) is original
    legal = tuple(dict(type='build_settlement', vertex=i) for i in (21, 12))
    monkeypatch.setattr(op, 'model_scores', lambda *args: [-2, -1])
    assert bot.choose(View('setup_settlement', actions=legal), 0) == legal[1]
    assert bot.diagnostics['setup'][0]['vertex'] == 12
    with pytest.raises(ValueError):
        bot.choose(View('setup_settlement', setup_index=7, actions=legal), 0)


def test_require_both_placements_and_exact_model_pick():
    logs = [dict(opening=dict(index=i, identity=op.PINS['checkpoint'], vertices=[0, 2],
                              scores=[-1, -2], best=0, vertex=0)) for i in (0, 7)]
    row = dict(rotation=0, diagnostics=[logs])
    with pytest.raises(ValueError):
        op.timings(row)
    logs.extend([dict(phase='setup_settlement', candidate_ms=10)]*2)
    assert op.timings(row) == ([10, 10], [10, 10])
    logs[0]['opening']['vertex'] = 2
    with pytest.raises(ValueError):
        op.timings(row)


def test_fresh_smoke_and_power():
    from tools.openhex.arena import check_power
    cfg = op.json.loads(op.SPEC.read_bytes())
    start, n = cfg['seeds']
    assert cfg['smoke_seed'] not in range(start, start+n)
    assert check_power(cfg)['joint'] >= .8
