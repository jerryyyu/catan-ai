import pytest

from scripts.vpto_perf_prod import candidate, digest, summarize


def test_preserve_serving_mixins():
    pytest.importorskip('torch')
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


@pytest.fixture
def position():
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving
    from test_hybrid_serving import _redealt_action
    if not (hybrid_serving.CHECKPOINTS / 'u158.npz').exists():
        pytest.skip('local u158 export required')
    return _redealt_action()


@pytest.mark.parametrize('path', ['solo', 'ladder'])
def test_private_redeal_matches_stock_and_is_legal(position, path):
    from catan_ai import api
    from scripts import openhex_daemon as daemon
    from scripts.vpto_perf_prod import seat
    game, actor, views = position
    name = api.SERVED_POLICY if path == 'solo' else daemon.LADDER_SEATS[daemon.LADDER_RELEASE][0]
    actions = [seat(name, 5, fast)[0].choose(view, actor)
               for fast in (False, True) for view in views]
    assert all(action == actions[0] for action in actions)
    assert actions[0] in game.legal_actions(actor)


def test_inference_fault_restores_solo_state(position, monkeypatch):
    from catan_ai import api
    from scripts.vpto_perf_prod import seat
    game, actor, views = position
    bot, _ = seat(api.SERVED_POLICY, 5, True)
    control = api.make_policy(api.T12S_POLICY, 5)
    expected = control.choose(views[0], actor)
    calls = []

    def fail(*args):
        calls.append(True)
        bot.rng.random()
        raise RuntimeError('injected joint inference failure')

    monkeypatch.setattr(bot.model, 'encode', fail)
    session = api.Session(game, (actor + 1) % 4, {actor: bot}, metadata={'opponent': api.SERVED_POLICY})
    with pytest.raises(RuntimeError, match='decision cap'):
        api.advance_bots(session, decision_cap=1)
    assert calls == [True]
    assert session.trace[0]['fallback'] == api.T12S_POLICY
    assert session.trace[0]['action'] == expected
    assert not session.bots[actor].enabled
    assert session.bots[actor].rng.getstate() == control.rng.getstate()
    assert bot.context is bot.tokens is bot.encoder is bot.prior is None
