from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_recover as recover  # noqa: E402


def test_reject_outside_training_pilot():
    for seed in (4499999,4500016,4500019,4880000):
        with pytest.raises(ValueError,match='TRAIN'):
            recover.validate_seed(seed)


def test_reject_mismatched_flag_or_action(monkeypatch):
    monkeypatch.setattr(recover,'reconstruct',lambda _: ([[42,0,False,2]],[]))
    g = dict(seed=4500000,winner=1,turns=75,actions=[])
    for draw in ([42,0,True,None],[42,0,False,1],[42,1,False,2]):
        with pytest.raises(ValueError,match='differ'):
            recover.compare(g,dict(seed=g['seed'],draws=[draw]))


def test_offer_and_exploration_stay_masked(monkeypatch):
    from types import SimpleNamespace
    from itertools import chain, repeat
    city = {'type':'build_city'}
    end = {'type':'end_turn'}
    offer = {'type':'offer_trade'}
    game = SimpleNamespace(phase='setup_settlement',current=0,winner=None,turn=1)
    phases = chain(repeat('setup_settlement',7),repeat('actions',3),['done'])
    def apply(seat,action):
        game.phase = next(phases)
        if game.phase=='done':
            game.winner=0
    game.apply=apply
    monkeypatch.setattr(recover,'Game',SimpleNamespace(new=lambda *args:game))
    monkeypatch.setattr(recover,'actor_view',lambda *args: SimpleNamespace(actions=[end,city]))
    values = iter([.01,.5,.5])
    monkeypatch.setattr(recover.random,'Random',lambda _:SimpleNamespace(random=lambda:next(values)))
    record = dict(seed=4500000,players=[],winner=0,turns=1,actions=[(0,end)]*9+[(0,offer),(0,city)])
    draws,labels = recover.reconstruct(record)
    assert draws==[[8,0,True,None],[9,0,False,None],[10,0,False,1]]
    assert labels==[dict(step=10,row=18,kind='build_city',target=1)]
