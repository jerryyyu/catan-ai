import pytest

from scripts.vpto_perf_prod import candidate, digest, summarize


def test_preserve_serving_mixins():
    from scripts.vpto_perf_picker import LazyPicker, ServingPlanner, OfferMixin

    class Dev(ServingPlanner):
        pass

    assert candidate(ServingPlanner) is LazyPicker
    assert candidate(Dev).__mro__[1:4] == (Dev, LazyPicker, ServingPlanner)
    assert not issubclass(candidate(Dev), OfferMixin)
    with pytest.raises(TypeError):
        candidate(object)


def test_timing_and_order():
    assert summarize([{'samples': [('setup', 1), ('setup', 3), ('play', 2)]}])['setup']['ms'][0] == 2
    assert digest([1, 2]) != digest([2, 1])
