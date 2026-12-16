from types import SimpleNamespace

import pytest

pytest.importorskip('torch')
from scripts import vpto_perf_single as single


def test_one_actual_build_per_seat(monkeypatch):
    n = single.native
    builds = []

    def build(role, seed):
        builds.append((role, seed))
        return SimpleNamespace(seed=seed)

    monkeypatch.setattr(n, 'planner', build)
    client = SimpleNamespace(enable_events=lambda: None)
    args = dict(client=client, color='red', seed=42, arg=n.stack.STEM)
    token = n._calls.set(n.Counter())
    try:
        control = n.vpto(**args)
        baseline = control.bridge.policy_for(control.game_id).inner
        assert builds == [('vpto', 0), ('vpto', baseline.seed)]
        builds.clear()
        first = single.vpto(**args)
        assert builds == [('vpto', baseline.seed)]
        policy = first.bridge.policy_for(first.game_id).inner
        assert policy is first.bridge.policy_for(first.game_id).inner
        other = single.vpto(**args)
        assert policy is not other.bridge.policy_for(other.game_id).inner
        assert builds == [('vpto', baseline.seed)] * 2
        with pytest.raises(ValueError, match='checkpoint'):
            single.vp(**dict(args, arg='unknown'))

        def reject(*_):
            raise ValueError('build failed')

        monkeypatch.setattr(n, 'planner', reject)
        with pytest.raises(ValueError, match='build failed'):
            single.vp(**args)
    finally:
        n._calls.reset(token)
