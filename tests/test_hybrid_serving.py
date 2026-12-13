"""Row 13 serving and the pinned T12s fallback."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

import test_p1_t10_serving

from catan_ai import api, hybrid_serving as hs
from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND

served_tmp = test_p1_t10_serving.served_tmp
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def source_checkout(monkeypatch):
    # The documented serving command imports scripts from the checkout root.
    monkeypatch.syspath_prepend(str(ROOT))


def test_runtime_imports_are_pinned():
    pytest.importorskip('torch')
    # A fresh interpreter excludes unrelated modules imported by test collection.
    probe = """
from pathlib import Path
import sys
from scripts.joint_rank import RankedPlanner
from scripts.joint_model import JointModel
from scripts.t13_policy_data import board_layout

root = Path.cwd()
for module in list(sys.modules.values()):
    if filename := getattr(module, '__file__', None):
        path = Path(filename).resolve()
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            if name.startswith(('scripts/', 'tools/')):
                print(name)
"""
    loaded = set(subprocess.check_output([sys.executable, '-c', probe], cwd=ROOT, text=True).splitlines())
    assert 'scripts/joint_rank.py' in loaded
    assert loaded <= hs.DEPENDENCIES.keys()


def test_match_predeclared_artifacts_and_picker():
    config = json.loads((ROOT / 'experiments/joint-172-hybrid158.json').read_bytes())
    assert hs.PICKER == config['picker']
    for name, key in [(hs.PRIMARY, 'joint'), (hs.ORIGINAL, 'original')]:
        pin = config['artifacts'][key]
        stem, digest, meta = hs.RELEASES[name]
        assert (stem, digest, meta) == (Path(pin['stem']).name, pin['npz_sha256'], pin['meta_sha256'])
        assert hashlib.sha256((hs.CHECKPOINTS / f'{stem}.meta.json').read_bytes()).hexdigest() == meta
        assert name in api.CHECKPOINT_POLICIES and name in api.PLACEMENT_WEIGHT_POLICIES
        assert name in api.VALUE_WEIGHT_POLICIES and api.NewGame(opponent=name).opponent == name


@pytest.mark.parametrize('damage', ['absent', 'npz', 'meta.json'])
def test_verified_default_and_explicit_fail_closed(tmp_path, monkeypatch, damage):
    from catan_ai import parameter_planner
    monkeypatch.setattr(parameter_planner, 'served_status', lambda: (True, None))
    monkeypatch.setattr(api, 'value_weights_status', lambda name: (True, None))
    monkeypatch.setattr(hs, 'CHECKPOINTS', tmp_path)
    if damage != 'absent':
        for stem, _, _ in hs.RELEASES.values():
            for ext in ['npz', 'meta.json']:
                (tmp_path / f'{stem}.{ext}').write_bytes(b'bad' if ext == damage else b'dummy')
    assert api.served_default() == (api.T12S_POLICY, api.BOTH_UNAVAILABLE)
    for name in hs.RELEASES:
        with pytest.raises(ValueError, match='unavailable'):
            make_policy(name, 0)


@pytest.mark.skipif(BACKEND != 'python', reason='API checkpoint')
def test_real_exports_recovery_and_live_fallback(tmp_path, monkeypatch):
    pytest.importorskip('torch')
    if not all((hs.CHECKPOINTS / f'{stem}.npz').is_file() for stem, _, _ in hs.RELEASES.values()):
        pytest.skip('release exports not installed')
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'records'))
    for stem, _, _ in hs.RELEASES.values():
        for ext in ['npz', 'meta.json']:
            f = f'{stem}.{ext}'
            (tmp_path / f).write_bytes((hs.CHECKPOINTS / f).read_bytes())
    monkeypatch.setattr(hs, 'CHECKPOINTS', tmp_path)
    for name in [hs.PRIMARY, hs.ORIGINAL]:
        assert api.served_default()[0] == name
        game = api.create_game(api.NewGame(seed=4, human_seat=3))
        gid = game['game_id']
        assert game['opponent'] == name
        assert api.sessions.pop(gid).metadata['joint_sha256'] == hs.RELEASES[name][1]
        assert api.load_session(gid).metadata['opponent'] == name
        api.sessions.pop(gid)
        (tmp_path / (hs.RELEASES[name][0] + '.npz')).write_bytes(b'corrupt')
        with pytest.raises(api.HTTPException) as exc:
            api.load_session(gid)
        assert exc.value.status_code == 409
    assert api.served_default()[0] == api.T12S_POLICY


def test_dependency_mismatch_stops_import(monkeypatch):
    hs._verify_dependencies()
    monkeypatch.setitem(hs.DEPENDENCIES, 'scripts/joint_union.py', '0' * 64)
    with pytest.raises(ValueError, match='joint_union'):
        hs._runtime(b'')


@pytest.fixture
def release_fixture(served_tmp, monkeypatch, tmp_path):
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner

    class StubPlanner(OpenHexTunedP1T12sPlanner):
        enabled = ranking = E = T = True
        broken = False

        def __init__(self, rng, model, picker, read_history):
            super().__init__(rng)

        def choose(self, view, seat):
            if self.enabled and self.broken:
                self.rng.random()
                self._oh_made.append('partial')
                raise ValueError('bad prior')
            return super().choose(view, seat)

    def runtime(raw):
        if raw == b'bad model':
            raise RuntimeError('load error')
        return StubPlanner, None

    monkeypatch.setattr(hs, '_runtime', runtime)
    monkeypatch.setattr(hs, 'CHECKPOINTS', tmp_path)

    def install(name, raw):
        stem = hs.RELEASES[name][0]
        digest = hashlib.sha256(raw).hexdigest()
        meta = json.dumps({'npz_sha256': digest}).encode()
        (tmp_path / f'{stem}.npz').write_bytes(raw)
        (tmp_path / f'{stem}.meta.json').write_bytes(meta)
        monkeypatch.setitem(hs.RELEASES, name, (stem, digest, hashlib.sha256(meta).hexdigest()))

    install(hs.PRIMARY, b'primary')
    install(hs.ORIGINAL, b'original')
    return StubPlanner, install


@pytest.mark.skipif(BACKEND != 'python', reason='API checkpoint')
def test_model_load_and_replay_refusal(release_fixture):
    _, install = release_fixture
    install(hs.PRIMARY, b'bad model')
    assert api.served_default() == (hs.ORIGINAL, api.HYBRID_UNAVAILABLE)
    gid = api.create_game(api.NewGame(seed=4, human_seat=1))['game_id']
    assert api.sessions.pop(gid).metadata['opponent'] == hs.ORIGINAL
    install(hs.ORIGINAL, b'changed')
    with pytest.raises(api.HTTPException) as exc:
        api.load_session(gid)
    assert exc.value.status_code == 409
    install(hs.ORIGINAL, b'bad model')
    assert api.served_default() == (api.T12S_POLICY, api.BOTH_UNAVAILABLE)


@pytest.mark.skipif(BACKEND != 'python', reason='API checkpoint')
def test_midgame_fallback_replays_when_fault_clears(release_fixture, caplog):
    from fastapi.testclient import TestClient
    planner, _ = release_fixture
    client = TestClient(api.app)
    result = client.post('/api/games', json={'seed': 79}).json()
    gid = result['game_id']
    url = f'/api/games/{gid}'
    state = result['state']
    planner.broken = True
    for _ in range(2):
        response = client.post(url + '/actions', json={'action': state['legal_actions'][0]})
        assert response.status_code == 200
        state = response.json()
    assert 'switching to T12s' in caplog.text
    session = api.sessions.pop(gid)
    assert [r['seat'] for r in session.trace if r.get('fallback') == api.T12S_POLICY] == [1, 2, 3]
    planner.broken = False
    response = client.get(url)
    assert response.status_code == 200 and response.json() == state
    for seat, bot in api.sessions[gid].bots.items():
        assert not bot.enabled and bot.rng.getstate() == session.bots[seat].rng.getstate()
        assert 'partial' not in bot._oh_made


def _redealt_action():
    import random
    from catan_ai.engine import Game, Resource
    from catan_ai.observation import Observation
    from test_openhex_tuned import _scramble

    game = Game.new(list('abcd'), 79)
    while game.phase.startswith('setup'):
        game.apply(game.current, game.legal_actions(game.current)[0])
    game.phase = 'actions'
    seat = game.current
    for i, player in enumerate(game.players):
        player.resources = {r: (1 if i == seat else int(j == i) * 3) for j, r in enumerate(Resource)}
    other = _scramble(game, seat, random.Random(12))
    assert any(x.resources != y.resources for x, y in zip(game.players, other.players, strict=True))
    views = [Observation.from_game(g, seat) for g in (game, other)]
    assert views[0] == views[1]
    return game, seat, views


@pytest.mark.skipif(BACKEND != 'python', reason='API checkpoint')
def test_hybrid_hidden_redeal(release_fixture):
    _, seat, views = _redealt_action()
    a, b = [make_policy(hs.PRIMARY, 5).choose(view, seat) for view in views]
    assert a == b


@pytest.mark.skipif(BACKEND != 'python', reason='API checkpoint')
def test_real_prior_failure_and_hidden_hands(monkeypatch):
    pytest.importorskip('torch')
    if not (hs.CHECKPOINTS / 'u158.npz').exists():
        pytest.skip('local 158k export absent')
    game, seat, views = _redealt_action()
    hybrid = make_policy(hs.PRIMARY, 5)
    assert hybrid.choose(views[0], seat) == make_policy(hs.PRIMARY, 5).choose(views[1], seat)
    expected = make_policy(api.T12S_POLICY, 5).choose(views[0], seat)

    def fail(*args):
        raise RuntimeError('injected prior failure')

    monkeypatch.setattr(type(hybrid), '_prior_scores', fail)
    session = api.Session(game, (seat + 1) % 4, {seat: make_policy(hs.PRIMARY, 5)},
                          metadata={'opponent': hs.PRIMARY})
    # Stop immediately after the first transition.
    with pytest.raises(RuntimeError, match='decision cap'):
        api.advance_bots(session, decision_cap=1)
    assert session.trace[0]['fallback'] == api.T12S_POLICY
    assert session.trace[0]['action'] == expected


def test_screened_counter_preserves_setup_and_engine():
    pytest.importorskip('torch')
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.unified_graph_features import GLOBAL, graph_features
    from scripts.joint_rank import screened_context

    game = Game.new(list('abcd'), 172)
    while game.phase.startswith('setup'):
        view = Observation.from_game(game, game.current)
        assert screened_context(view) is view
        game.apply(game.current, game.legal_actions(game.current)[0])
    view = Observation.from_game(game, game.current)
    assert graph_features(view)[GLOBAL][11] == 1
    assert graph_features(screened_context(view))[GLOBAL][11] == 0
    assert game.setup_index == view.setup_index == 8


@pytest.mark.skipif(BACKEND != 'python', reason='API checkpoint')
def test_openhex_and_native_hybrid_policy_parity(monkeypatch):
    pytest.importorskip('torch')
    import random
    from dataclasses import replace
    from tools.openhex.client import REFERENCE
    if not (REFERENCE / 'openhex/engine.py').exists() or not (hs.CHECKPOINTS / 'u158.npz').exists():
        pytest.skip('needs local reference and release export')
    monkeypatch.syspath_prepend(str(ROOT / 'scripts'))
    import openhex_replay_rows as ohr
    from catan_ai.observation import Observation
    from scripts.joint_inputs import joint_inputs
    from scripts.joint_rank import RankedPlanner, screened_context
    from tools.openhex.state import reconstruct

    archive = ROOT / 'tests/fixtures/openhex/archive/replays'
    replay = json.loads(next(iter(sorted(archive.glob('*.json')))).read_text())
    snapshots, _ = ohr.fold(replay)
    board = ohr.static_board(replay)
    for _, state, colors in snapshots:
        for color in colors:
            game, arena, _ = reconstruct(ohr.seat_view(state, color), color, board, decision='actions')
            if not any(a['type'].startswith('build_') for a in arena.actions):
                continue
            # Isolate the counter on a common board, menu and public history.
            assert arena.setup_index == 0
            game.setup_index = 8
            native = replace(Observation.from_game(game, arena.seat), events=arena.events)
            assert joint_inputs(screened_context(native)) == joint_inputs(arena)
            served = make_policy(hs.PRIMARY, 5)
            control = RankedPlanner(random.Random(5), served.model, hs.PICKER.copy(), None)
            for call in ('_prior_scores', '_beam_scores'):
                expected = getattr(control, call)(arena, arena.actions)
                assert getattr(served, call)(native, native.actions) == expected
                assert getattr(control, call)(native, native.actions) != expected
            assert served.choose(native, native.seat) == control.choose(arena, arena.seat)
            assert game.setup_index == native.setup_index == 8
            return
    pytest.fail('no build decision in reference replay')
