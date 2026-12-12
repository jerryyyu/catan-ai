from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from scripts.joint_full_eval import CFG, hits, summary  # noqa: E402


def test_hits_exclude_masked_and_score_short_menus():
    logits = torch.arange(15).reshape(3, 5)
    assert hits(logits, torch.tensor([-100, 3, 0])).tolist() == [[False, True], [False, False]]
    assert hits(logits[:, :1], torch.tensor([0, -100, -100])).tolist() == [[True, True]]


def test_speed_cannot_hide_a_changed_hit():
    g = dict(rows=3, scored=2, flips=0, dense=[20, 15], selected=[10, 10])
    games = [g]*(3*CFG['games_per_source'])
    assert summary(games)['passed']
    games[-1] = dict(g, flips=1)
    assert not summary(games)['passed']
    with pytest.raises(ValueError):
        summary(games[:-1])
