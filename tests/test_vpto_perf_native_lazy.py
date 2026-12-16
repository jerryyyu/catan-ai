import pytest

pytest.importorskip("torch")
from scripts import vpto_perf_native_lazy as candidate
from scripts import vpto_perf_query as query
from scripts import vpto_perf_stack as stack


@pytest.mark.parametrize('role', ['vp', 'vpto'])
def test_lazy_native_seat_legality_and_privacy(role, monkeypatch):
    import os
    import random
    from catan_ai.engine import Game, RESOURCES
    from catan_ai.observation import Observation

    if os.getenv('CATAN_TILES_ACCEL') != '1' or not (stack.vs.ROOT / 'checkpoints/value-t15c.npz').exists():
        pytest.skip('needs integrated compact native build and local exports')
    pytest.importorskip('tools.openhex.u158_accel')
    pytest.importorskip('tools.openhex.fast_encode')
    native = pytest.importorskip('catan_ai._tiles_accel')
    if not hasattr(native, 'forward_query_f32'):
        pytest.skip('requires #502')
    monkeypatch.setenv('CATAN_ARENA_TILES_DTYPE', 'float32')
    game = Game.new(list('abcd'), 173)

    def choose(g, fast):
        bot = candidate.planner(role, 173) if fast else query.planner(role, 173, False)
        obs = Observation.for_policy(g, g.current, bot)
        from tools.openhex.decide_counted import CountedPolicy
        with stack.observe_game() as reports:
            wrapped = CountedPolicy(bot, lambda: [])
            action = wrapped.choose(obs, g.current)
        assert reports == [stack.observed_identity(bot)]
        if fast and g.phase == "actions":
            assert bot.native_score_calls > 0
            assert bot.admission_identity()["lazy_backend"] == "u158-accelerate-f32"
        assert action in obs.legal_actions(g.current)
        return action

    def check(g):
        expected = choose(g, False)
        assert expected == choose(g, True)
        hidden = g.clone()
        random.Random(7).shuffle(hidden.deck)
        assert hidden.deck != g.deck
        for i, p in enumerate(hidden.players):
            if i != g.current and g.phase == 'actions':
                p.resources = {r: 5 if r == RESOURCES[1] else 0 for r in RESOURCES}
                p.development = [('monopoly', 1)]
        from scripts.vpto_perf_road import road_cache
        with road_cache() as stats:
            assert expected == choose(g, True)
            assert expected == choose(hidden, True)
            if g.phase == 'actions':
                assert stats().hits > 0

    check(game)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase, game.rolled = 'actions', 6
    for i, p in enumerate(game.players):
        if i != game.current:
            p.resources = {r: 5 if r == RESOURCES[2] else 0 for r in RESOURCES}
            p.development = [('knight', 1)]
        else:
            p.resources = dict(zip(RESOURCES, (0, 0, 0, 2, 3), strict=True))
    check(game)



@pytest.mark.parametrize('extra', [[], ['--cache-roads'], ['--reuse-setup-actions'],
                                   ['--reuse-setup-actions', '--cache-roads']])
def test_native_screen_main_uses_plugin_context(monkeypatch, tmp_path, extra):
    import runpy
    import sys
    from scripts import vpto_perf_native_screen as screen
    seen = []
    monkeypatch.setattr(screen, 'run', lambda out, ref, **options: seen.append((out, ref, options)))
    monkeypatch.setattr(sys, 'argv', ['trial', str(tmp_path / 'run'), str(tmp_path / 'ref'), *extra])
    runpy.run_path(screen.__file__, run_name='__main__')
    assert seen == [(tmp_path / 'run', tmp_path / 'ref', dict(
        cache_roads='--cache-roads' in extra, reuse_actions='--reuse-setup-actions' in extra))]


def test_native_screen_rejects_resealed_reference(tmp_path):
    import hashlib
    from scripts import vpto_perf_native_screen as screen
    (tmp_path / 'run').mkdir()
    raw = (b'{"head":"19fb17d6fca14891a4b1bd33991ea9f05a7e8599"}\n' + b'{}\n' * 32 + b'{"matched":32}\n')
    (tmp_path / 'run/pairs.jsonl').write_bytes(raw)
    (tmp_path / 'SHA256SUMS').write_text(hashlib.sha256(raw).hexdigest() + '  run/pairs.jsonl\n')
    with pytest.raises(ValueError, match='reference'):
        screen.reference(tmp_path)
