from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("torch")
from scripts import joint_picker_continue as c  # noqa:E402


def test_heldout_across_sources():
    roles = dict(train=[("greedy-1", 20)], dev=[("greedy-1", 19)])
    c.validate_dev(roles, {"19": []})
    for bad in (dict(roles, train=[("other", 19)]), dict(roles, dev=[("other", 19)])):
        with pytest.raises(ValueError):
            c.validate_dev(bad, {"19": []})
    with pytest.raises(ValueError):
        c.validate_dev(dict(train=[], dev=[("greedy-1", 20)]), {"20": []})


def test_diagnostic_cannot_override_gate(monkeypatch):
    cfg = dict(seed=10, games=2, bootstrap=50, max_p95_ms=2000)

    def sample(hit):
        return {
            s: [
                dict(
                    index=1,
                    kind="end_turn",
                    ranked_hit=hit,
                    after=True,
                    pick_kind="end_turn" if hit else "bank_trade",
                    ranked_ms=1.0,
                )
            ]
            for s in ("a", "b")
        }

    monkeypatch.setattr(c, "parent", lambda: dict(games=sample(False)))
    result = c.compare(sample(True), sample(True), cfg)
    assert result["vs_six"]["passed"] and not result["passed"]
