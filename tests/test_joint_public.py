from collections import Counter
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_public import PublicExtractor, SKIP_OFFERS, Unmapped, read, shard  # noqa: E402
from scripts.joint_openhex import JointExtractor  # noqa: E402


def extractor():
    obj = object.__new__(PublicExtractor)
    obj.order = ['white', 'red', 'blue', 'orange']
    obj.pending = []
    obj.decisions = []
    obj.skipped = Counter()
    obj.history = []
    return obj


@pytest.mark.parametrize('reason', sorted(SKIP_OFFERS))
def test_unsupported_proposal_retains_only_public_history(monkeypatch, reason):
    obj = extractor()

    def fail(self, *args):
        self.pending.append(object())
        raise Unmapped(reason)

    monkeypatch.setattr(JointExtractor, 'decide', fail)
    obj.decide(None, 'red', dict(type='proposeTrade', offering={'wheat': 2}, requesting={'wood': 1}))
    assert obj.skipped == {reason: 1}
    assert obj.history == [dict(seat=1, action=dict(type='offer_trade', give={'grain': 2}, receive={'lumber': 1}))]
    assert not obj.decisions and not obj.pending


def test_counter_not_mislabeled_as_broadcast_and_other_errors_fail_closed(monkeypatch):
    obj = extractor()
    obj.decide(None, 'white', dict(type='proposeTrade', counterTo=0))
    assert obj.skipped == {'counter_offer': 1}
    assert not obj.history and not obj.pending

    def fail(*args):
        raise Unmapped('unrecognized')

    monkeypatch.setattr(JointExtractor, 'decide', fail)
    with pytest.raises(Unmapped):
        obj.decide(None, 'white', dict(type='proposeTrade'))


def test_public_shards_are_disjoint_and_never_extend_into_test(tmp_path):
    train = dict.fromkeys(range(9000000, 9001566))
    assert [k for i in range(16) for k in shard(train, i)] == list(train)
    for i in (-1, 16):
        with pytest.raises(ValueError):
            shard(train, i)
    (tmp_path / 'replays').mkdir()
    (tmp_path / 'replays' / 'x.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='changed public replay'):
        read(tmp_path, 'x', 'changed', {})
