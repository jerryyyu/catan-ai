import pytest
from scripts.vpto_perf_pool_stats import ORDER, summarize


def fixture():
    return [[dict(arm=arm, start=i*10**9, stop=i*10**9+(j+1)*10**8)
             for i, arm in enumerate(ORDER)] for j in range(8)]


def test_elapsed_includes_slowest_board():
    workers = fixture()
    stats = summarize(workers)
    assert stats['seconds'] == [0.8]*6
    assert stats['games_s']['stock'] == 40
    assert stats['fast_geometry']['worker_interval'] == [1., 1.]
    workers[0][0]['stop'] = 2*10**9
    with pytest.raises(ValueError, match='overlapping'):
        summarize(workers)
    with pytest.raises(ValueError, match='incomplete'):
        summarize(workers[:-1])


def test_single_build_order_is_explicit():
    from scripts.vpto_perf_pool_stats import SINGLE
    workers = fixture()
    for worker in workers:
        for phase, arm in zip(worker, SINGLE, strict=True):
            phase['arm'] = arm
    with pytest.raises(ValueError, match='reordered'):
        summarize(workers)
    result = summarize(workers, SINGLE)
    assert result['geometry_single']['rate_ratio'] == 1
    assert result['stock_single']['paired_passes'] == [1, 1]
    assert result['games_s']['single'] == 40
