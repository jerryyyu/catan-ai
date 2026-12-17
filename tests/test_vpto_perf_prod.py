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
    actions = [seat(name, 5, variant)[0].choose(view, actor)
               for variant in ('stock', 'lazy') for view in views]
    assert all(action == actions[0] for action in actions)
    assert actions[0] in game.legal_actions(actor)


@pytest.mark.parametrize('variant', ['lazy', 'native'])
def test_inference_fault_restores_solo_state(position, monkeypatch, variant):
    from catan_ai import api
    from scripts.vpto_perf_prod import seat
    game, actor, views = position
    if variant == 'native':
        backend = pytest.importorskip('tools.openhex.u158_accel')
        if not backend.ensure_built()['accelerate']:
            pytest.skip('requires Accelerate')
    bot, _ = seat(api.SERVED_POLICY, 5, variant)
    control = api.make_policy(api.T12S_POLICY, 5)
    expected = control.choose(views[0], actor)
    calls = []

    def fail(*args, **kwargs):
        calls.append(True)
        bot.rng.random()
        raise RuntimeError('injected joint inference failure')

    if variant == 'native':
        monkeypatch.setattr(backend, 'model_scores', fail)
    else:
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


def test_reject_changed_or_mislabelled_seat(position):
    from catan_ai import api
    from scripts.vpto_perf_prod import seat, verify_seats
    name = api.SERVED_POLICY
    expected = [seat(name, i, 'lazy') for i in range(3)]
    bots = [b for b, _ in expected]
    assert verify_seats(expected, bots, name, 'lazy') == expected[0][1]
    with pytest.raises(ValueError, match='serving seat'):
        verify_seats(expected, [bots[0], bots[0], bots[2]], name, 'lazy')
    with pytest.raises(ValueError, match='serving path'):
        verify_seats(expected, bots, name, 'stock')
    with pytest.raises(ValueError, match='serving path'):
        verify_seats(expected, bots, 'planner_hybrid_158k_d12', 'lazy')
    bots[1].joint_sha256 = 'changed'
    with pytest.raises(ValueError, match='serving seat'):
        verify_seats(expected, bots, name, 'lazy')


def test_paired_stats_whole_game_resampling():
    from scripts.vpto_perf_prod_stats import paired_stats

    def game(i, t):
        return dict(seed=21500000+i, replay=str(i), identity='stock', wall=t,
                    samples=[('actions', t)]*(i+1))

    a = [game(0, 2.), game(1, 4.)]
    b = [game(0, 1.), game(1, 4.)]
    report = paired_stats(a, b)
    assert report['game_speedup'] == dict(point=6/5, ci95=[1., 2.])
    assert report['decision_speedup']['point'] == 10/9
    assert report['p95_delta_ms'] == dict(point=0., ci95=[-1., 0.])
    assert paired_stats(a[:1], b[:1])['decision_speedup']['ci95'] is None
    for changes in (dict(replay='x'), dict(samples=[('roll', 1)]), dict(seed=21500001),
                    dict(wall=float('inf')), dict(samples=[('actions', -1.)])):
        with pytest.raises(ValueError):
            paired_stats(a, [dict(b[0], **changes), b[1]])


@pytest.mark.parametrize('path', ['solo', 'ladder'])
def test_native_private_redeal_and_backend(position, path):
    from catan_ai import api
    from scripts import openhex_daemon as daemon
    from scripts.vpto_perf_prod import seat, actual_identity
    backend = pytest.importorskip('tools.openhex.u158_accel')
    if not backend.ensure_built()['accelerate']:
        pytest.skip('requires Accelerate')
    game, actor, views = position
    name = api.SERVED_POLICY if path == 'solo' else daemon.LADDER_SEATS[daemon.LADDER_RELEASE][0]
    expected = seat(name, 5, 'stock')[0].choose(views[0], actor)
    for view in views:
        bot, info = seat(name, 5, 'native')
        assert bot.choose(view, actor) == expected
        assert expected in game.legal_actions(actor)
        assert bot.native_calls > 0 and info['joint'] == bot.joint_native.digest
        with pytest.raises(ValueError, match='serving path'):
            actual_identity(bot, name, 'lazy')


def test_combined_against_stock_and_existing_comparisons():
    from scripts.vpto_perf_prod import comparison
    for path in ('solo', 'ladder'):
        assert comparison(path, combined=True) == (('stock', 'native'), path == 'ladder')
        assert comparison(path, native=True) == (('lazy', 'native'), False)
        assert comparison(path) == (('stock', 'lazy'), False)
        with pytest.raises(ValueError):
            comparison(path, combined=True, native=True)
    assert comparison('ladder', board=True) == (('lazy', 'board'), True)
    with pytest.raises(ValueError):
        comparison('solo', board=True)


def test_f64_only_changes_both_kernels():
    from scripts.vpto_perf_prod import comparison, expected_tiles, matching_model
    base = dict(expected_tiles('native'), joint='joint', value='value', setup='setup')
    candidate = {**base, **expected_tiles('f64')}
    assert comparison('solo', f64=True) == (('native', 'f64'), False)
    assert comparison('ladder', f64=True) == (('native', 'f64'), True)
    assert matching_model(candidate, base, 'f64')
    assert not matching_model(candidate, base, 'native')
    assert not matching_model(base, base, 'f64')
    for drift in [dict(setup_kernel='numpy'), dict(tiles_dtype='float32'), dict(value='other'), dict(joint='other')]:
        assert not matching_model({**candidate, **drift}, base, 'f64')
    with pytest.raises(ValueError):
        comparison('solo', f64=True, combined=True)


@pytest.mark.parametrize('path', ['solo', 'ladder'])
def test_f64_private_redeal_and_scope_restoration(position, path):
    import os
    from catan_ai import api, engine
    from scripts import openhex_daemon as daemon
    from scripts.vpto_perf_prod import seat, matching_model

    if engine.BACKEND != 'cython' or os.getenv('CATAN_TILES_ACCEL') != '1':
        pytest.skip('run with CATAN_TILES_ACCEL=1 through cython_run with #415 and #498')
    pytest.importorskip('tools.openhex.u158_accel')
    from catan_ai.tiles_value import use_tiles_accel_f64
    game, actor, views = position
    name = api.SERVED_POLICY if path == 'solo' else daemon.LADDER_SEATS[daemon.LADDER_RELEASE][0]
    base, pin = seat(name, 5, 'native')
    expected = base.choose(views[0], actor)
    assert expected in game.legal_actions(actor)
    for view in views:
        with use_tiles_accel_f64():
            bot, info = seat(name, 5, 'f64')
            assert matching_model(info, pin, 'f64')
            assert bot.choose(view, actor) == expected
            assert bot.native_calls > 0
        assert seat(name, 5, 'native')[1] == pin
