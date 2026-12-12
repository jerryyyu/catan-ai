import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_hybrid_a2 as screen
from tools.openhex.arena import check_power


def test_design():
    used = set()
    for version in ('158', '500'):
        for field in ('production', 'greedy'):
            cfg = json.loads(screen.checked(f'{version}-{field}').read_bytes())
            assert check_power(cfg)['joint'] >= .9
            assert cfg['gates'][0]['field'] == field
            assert cfg['gates'][0]['min_point'] == .005
            assert cfg['analysis']['alpha'] == .05/16
            start, count = cfg['seeds']
            assert cfg['smoke_seed'] == start+count
            block = set(range(start, start+count+1))
            assert not block & used
            used.update(block)
            assert all(arm['candidate'].endswith(':runs/u'+version) for arm in cfg['matchups'])


def test_hybrid_switch():
    pytest.importorskip('torch')
    from scripts.joint_rank import RankedPlanner
    cls = screen.planner_class()
    assert cls._pick is RankedPlanner._pick
    assert cls._openhex_sequences is RankedPlanner._openhex_sequences
    assert cls.A2 and not cls.A1 and not cls.P
    policy = object.__new__(cls)
    policy.critic_stats = dict(answers_accepted=0, answers_rejected=0)
    events = []
    policy.record = events.append
    accept, reject = {'type': 'accept_trade'}, {'type': 'reject_trade'}
    view = SimpleNamespace(phase='trade_response', trade_offer={}, actions=[accept, reject])
    for gains, action in [((.02,.01),accept), ((.01,.01),accept), ((.01,.02),reject), ((0,-.02),reject)]:
        policy.answer_gains = lambda *_, fixed=gains: fixed
        assert policy.choose(view, 0) == action
        assert events[-1] == {'a2_answer': action['type'], 'could_accept': True}
    view.actions = [reject]
    assert policy.choose(view, 0) == reject
    assert events[-1]['could_accept'] is False
