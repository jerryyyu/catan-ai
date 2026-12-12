from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_direct_contrast as d  # noqa: E402


def test_comparison_uses_same_seed_and_seat_and_clusters_by_board():
    def games(direct):
        for seed in (1, 2):
            for i in range(4):
                yield dict(seed=seed, rotation=i, candidate_won=direct and seed == 1,
                           vp=list(range(4)), candidate_builds_and_trades=dict(
                               settlements=2, completed_trades=int(direct)))

    a = d.stats(list(games(True))[::-1])
    b = d.stats(games(False))
    c = d.contrasts(a, b)
    assert c['wins']['delta'] == 0.5
    assert c['wins']['board_ci95'] == pytest.approx([-.48, 1.48])
    assert c['vp']['delta'] == 0 and c['completed_trades']['delta'] == 1
    a.pop((1, 3))
    with pytest.raises(ValueError, match='unmatched'):
        d.contrasts(a, b)
    with pytest.raises(ValueError, match='incomplete'):
        d.contrasts(a, a)


def test_only_direct_is_deferred_and_both_use_same_checkpoint():
    cfg = d.h.config()
    first, prod, original, direct = cfg['matchups']
    assert [a['name'] for a in (first, prod, original, direct)] == ['hybrid', 'production', 'original', 'direct']
    assert first['candidate'].split(':')[-1] == direct['candidate'].split(':')[-1] == 'runs/u158'
    assert first['opponents'] == direct['opponents']
    assert all('direct' not in (r['candidate'], r['control']) for r in cfg['gates'] + cfg['reported'])
