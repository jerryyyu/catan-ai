from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_teacher_pilot as p  # noqa: E402


def test_selection_requires_order_and_excludes_dev_and_probe(monkeypatch):
    seeds = [11608192, 11608193, 11608194, 11608195]
    cache = dict(outcomes=[dict(seed=s) for s in seeds])
    train = [['greedy-4', s] for s in seeds]
    fit = dict(roles=dict(train=train, dev=[]))
    monkeypatch.setattr(p, 'SIZE', 2)
    monkeypatch.setattr(p, 'SEEDS', p.hashlib.sha256(p.json.dumps(seeds[1:3]).encode()).hexdigest())
    assert p.select(fit, cache) == seeds[1:3]
    fit['roles']['dev'].append(['other', seeds[2]])
    with pytest.raises(ValueError, match='pilot seeds'):
        p.select(fit, cache)
    train.reverse()
    with pytest.raises(ValueError, match='training shard'):
        p.select(fit, cache)


def test_exact_trace_and_winner_are_required():
    old = dict(seed=1, actions=99, turns=20, winner_position=0, action_trace_sha256='a')
    current = dict(seed=1, seat_base=p.participant_seed(1, 0, 0), use='training-only',
                   coverage=dict(policy_wire=dict(labels=9)), counts=dict(policy=9),
                   colors=list('abcd'), outcome=dict(winner='a', actions=99, turns=20),
                   action_trace_sha256='b', truncated=False)
    assert not p.compare(current, old)
    current['action_trace_sha256'] = 'a'
    assert p.compare(current, old)
    with pytest.raises(ValueError, match='different outcome'):
        p.compare(current, dict(old, winner_position=1))
    with pytest.raises(ValueError, match='invalid game'):
        p.compare(dict(current, seat_base=1), old)
    with pytest.raises(ValueError, match='invalid game'):
        p.compare(dict(current, counts=dict(policy=8)), old)


def test_corrupt_seal_rejected(tmp_path):
    path = tmp_path/'data.json'
    p.write(path, dict(row=1))
    digest = p.sha256(path)
    with pytest.raises(FileExistsError):
        p.write(path, dict(row=2))
    path.write_text('{}')
    with pytest.raises(ValueError, match='changed input'):
        p.pinned(path, digest)
