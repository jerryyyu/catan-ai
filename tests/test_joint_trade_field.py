from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_trade_field as trade  # noqa: E402
from catan_ai.openhex_tuned import OpenHexTunedPlanner  # noqa: E402


def test_only_new_production_slots_trigger_ranking(monkeypatch):
    offer = dict(type='offer_trade', give={'wool': 1, 'brick': 1}, receive={'ore': 1}, recipient=2)
    extra = dict(offer, give={'wool': 1})
    bot = SimpleNamespace(T=True, _oh_turn=None, _oh_made=[], stats={'oh_offers': 0},
                          ranked_offers=lambda v, s: [(1., offer)], _world=lambda v: None)
    hist = Mock(return_value=(3, ()))
    trace = []
    trade.attach(bot, hist, None, None, trace)
    monkeypatch.setattr(trade, 'menu', lambda *a, **kw: [offer, extra])
    monkeypatch.setattr(trade, 'expand', lambda c, m, p, *_: c if trade.key(extra) in p else c+[(0., extra)])
    monkeypatch.setattr(trade, 'rerank', lambda v, h, c, *_: c[::-1])
    def step(action):
        return OpenHexTunedPlanner._end_of_turn_offer(bot, SimpleNamespace(turn=7, phase='actions'), 0, action)
    end = dict(type='end_turn')
    assert step(dict(type='build_road'))['type'] == 'build_road'
    assert step(end) == extra
    assert step(end) == offer
    assert step(end) == end
    assert [r['added'] for r in trace] == [True, False]
    assert hist.call_count == bot.stats['oh_offers'] == 2


def test_incompatible_stem_rejected():
    with pytest.raises(ValueError, match='unexpected trade plugin'):
        trade.models('runs/field-172')
