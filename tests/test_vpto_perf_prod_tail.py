import pytest

from scripts.vpto_perf_prod_tail import phase_budget


def test_reorder_tail_and_keep_zero_cost_calls():
    # With settlement free, p95 interpolates between 1 and 10 (not 10 and 100).
    samples = [('roll', 1.)] * 19 + [('actions', 10.), ('setup_settlement', 100.)]
    data = phase_budget(samples, 5.)
    assert data['at_or_above_p95'] == {'actions': 1, 'setup_settlement': 1}
    assert data['hypothetical']['all_setup']['zero_cost_p95_ms'] == 1.
    assert data['hypothetical']['actions']['required_speedup'] == pytest.approx(2.)


def test_unchanged_phase_can_prevent_target():
    data = phase_budget([('actions', 10.)] * 20 + [('setup_road', 2.)], 7.)
    assert data['hypothetical']['all_setup']['required_speedup'] is None
    assert data['hypothetical']['actions']['required_speedup'] == pytest.approx(10 / 7)
    with pytest.raises(ValueError):
        phase_budget([('actions', float('nan'))], 1.)


def test_equal_floor_can_be_reached_by_finite_speedup():
    data = phase_budget([('actions', 10.)] * 18 + [('roll', 5.)] * 2, 5.)
    assert data['hypothetical']['actions']['required_speedup'] == pytest.approx(2.)


def test_reader_checks_pairing_and_model():
    import json
    from scripts.vpto_perf_prod import expected_tiles
    from scripts.vpto_perf_prod_stats import paired_stats
    from scripts.vpto_perf_prod_tail import analyze

    pin = dict(expected_tiles('native'), value='pinned')
    base = dict(seed=21500000, variant='native', samples=[('actions', 10.)],
                identity=pin, replay='same', wall=1.)
    fast = dict(base, variant='f64', samples=[('actions', 8.)],
                identity={**pin, **expected_tiles('f64')})
    rows = [dict(variants=['native', 'f64'], path='solo', geometry=False),
            dict(identity=pin), dict(build=dict(accelerate=True)), dict(tiles_sha256='abc'),
            base, fast, dict(paired=paired_stats([base], [dict(fast, identity=pin)]))]
    assert analyze(map(json.dumps, rows))['native']['target_ms'] == pytest.approx(7.)
    fast['replay'] = 'changed'
    with pytest.raises(ValueError, match='replay'):
        analyze(map(json.dumps, rows))
    fast['identity']['value'] = 'different'
    with pytest.raises(ValueError, match='identity'):
        analyze(map(json.dumps, rows))
