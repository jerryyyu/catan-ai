from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_steal as s  # noqa: E402


def test_relative_opponent_index_and_production_tie():
    a, b = [dict(type="steal", victim=v) for v in (0, 3)]
    obs = SimpleNamespace(seat=2, actions=(a, b))
    p = np.array([[0.1, 0.3, 0.2, 0.2, 0.2], [0.6, 0.1, 0.1, 0.1, 0.1], [0.2] * 5])
    wanted = np.array([True, False, False, False, False])
    assert s.select(obs, b, p, wanted) == a
    assert s.select(obs, b, np.full_like(p, 0.2), wanted) == b
    with pytest.raises(ValueError):
        s.select(obs, {}, p, wanted)


def test_hidden_input_refused_and_other_decisions_untouched():
    policy = SimpleNamespace(choose=lambda obs, seat: obs.actions[-1])
    arm = s.Overlay(policy, None, None)
    obs = SimpleNamespace(phase="actions", seat=0, actions=({}, {}), players=[SimpleNamespace(resources={})] * 4)
    assert arm.choose(obs, 0) == {}
    obs.phase = "steal"
    with pytest.raises(ValueError, match="private"):
        arm.choose(obs, 0)


def test_gate_counts_unchanged_rows_and_games():
    a = dict(before=0.1, after=0.2, changed=True, ms=20.0)
    b = dict(before=0.1, after=0.1, changed=False, ms=20.0)
    m = s.summary(dict.fromkeys(range(21), [a, a, a, b]))
    assert m["passed"] and m["n"] == 84 and m["ci95"] == pytest.approx([0.075, 0.075])
    assert not s.summary(dict.fromkeys(range(19), [a] * 4))["passed"]


def test_transfer_requires_same_production_scores_and_decisions():
    old = dict(index=12, before=0.2, after=0.25)
    new = dict(old, after=0.5)
    assert s.paired({3: [new]}, {"3": [old]}) == dict(gain=0.25, ci95=[0.25, 0.25])
    for invalid in ({"4": [old]}, {"3": []}, {"3": [dict(old, before=0)]}, {"3": [dict(old, index=13)]}):
        with pytest.raises(ValueError):
            s.paired({3: [new]}, invalid)
