from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_partner as partner  # noqa: E402
from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402


def test_only_accepted_partners_even_when_cancel_is_top(monkeypatch):
    obs = Observation.from_game(Game.new(list('abcd'), 17), 0)
    logits = Mock(return_value=[7, 0, 1])
    monkeypatch.setattr(partner, 'model_scores', logits)
    assert partner.select_partner(None, obs, (), {}, [3, 1]) == 3
    assert logits.call_args.args[1].events == ()
    logits.return_value = [7, float('nan'), 1]
    with pytest.raises(ValueError):
        partner.select_partner(None, obs, (), {}, [1, 2])
    with pytest.raises(ValueError):
        partner.select_partner(None, obs, (), {}, [1, 1])


@pytest.mark.parametrize('accepting', [[], ['b'], ['b', 'c']])
def test_real_offer_driver_only_intercepts_multiple(monkeypatch, accepting):
    client = Mock()
    client.get_board.return_value = dict(board={})
    client.submit_action.return_value = dict(success=True)
    terms = dict(offering={'ore': 1}, requesting={'brick': 1})
    trade = dict(tradeId=42, proposer='a', accepting=accepting, **terms)
    client.get_state.return_value = dict(state=dict(trades=[trade]), your_color='a')
    driver = partner.PartnerDriver(client, SimpleNamespace(diagnostics=[]), 'g', offer_wait=0)
    driver.model = None
    driver.history = Mock(return_value=(0, ()))
    seats = SimpleNamespace(engine='abcd'.index, color='abcd'.__getitem__)
    monkeypatch.setattr(partner, 'reconstruct', lambda *a, **kw: (None, None, dict(seats=seats)))
    select = Mock(return_value=2)
    monkeypatch.setattr(partner, 'select_partner', select)
    driver._offer(dict(action=dict(type='proposeTrade', **terms), recipient='b',
                       engine_action=dict(give=terms['offering'], receive=terms['requesting'])), 'a')
    assert driver.pending is None
    assert select.call_count == driver.history.call_count == int(len(accepting) > 1)
    assert client.submit_action.call_count == 2
    action = client.submit_action.call_args.args[1]
    assert action == (dict(type='confirmTrade', tradeId=42, partner=accepting[-1])
                      if accepting else dict(type='cancelTrade', tradeId=42))


def test_partner_screen_controls_four_production_comparisons():
    import json
    from tools.openhex.arena import AdmissionRefused, check_power

    cfg = json.loads(partner.SPEC.read_bytes())
    assert cfg['multiplicity'] == 4 and cfg['analysis']['alpha'] == .05/4
    assert cfg['seeds'] == [14760000, 384]
    assert check_power(cfg)['joint'] >= .80
    with pytest.raises(AdmissionRefused, match='underpowered'):
        check_power(dict(cfg, seeds=[14760000, 256]))
    with pytest.raises(AdmissionRefused, match='alpha'):
        check_power(dict(cfg, analysis=dict(cfg['analysis'], alpha=.05)))
