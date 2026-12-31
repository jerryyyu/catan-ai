"""Row 13 serving and the pinned T12s fallback."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_serving import exports  # noqa: F401 (a fixture)

from catan_ai import api, hybrid_serving as hs
from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND
from catan_ai.serving import T12S, status

ROOT = Path(__file__).resolve().parents[1]


def served():
    now = status()
    return now.default, now.reason


def test_runtime_imports_are_pinned():
    pytest.importorskip('torch')
    # A fresh interpreter excludes unrelated modules imported by test collection.
    probe = """
from pathlib import Path
import sys
from scripts.joint_rank import ServingPlanner
from scripts.joint_model import JointModel, board_layout

root = Path.cwd()
for module in list(sys.modules.values()):
    if filename := getattr(module, '__file__', None):
        path = Path(filename).resolve()
        if path.is_relative_to(root):
            name = path.relative_to(root).as_posix()
            if name.startswith(('scripts/', 'tools/')):
                print(name)
"""
    loaded = set(subprocess.check_output([sys.executable, '-c', probe], cwd=ROOT, text=True,
                                         env=os.environ | {'PYTHONPATH': str(ROOT / 'src')}).splitlines())
    assert 'scripts/joint_rank.py' in loaded
    assert loaded == hs.DEPENDENCIES.keys()


def test_match_predeclared_artifacts_and_picker():
    config = json.loads((ROOT / 'experiments/joint-172-hybrid158.json').read_bytes())
    assert config['picker'] == hs.PICKER
    for name, key in [(hs.PRIMARY, 'joint'), (hs.ORIGINAL, 'original')]:
        pin = config['artifacts'][key]
        stem, digest, meta = hs.RELEASES[name]
        assert (stem, digest, meta) == (Path(pin['stem']).name, pin['npz_sha256'], pin['meta_sha256'])
        assert hashlib.sha256((hs.CHECKPOINTS / f'{stem}.meta.json').read_bytes()).hexdigest() == meta
        assert api.NewGame(opponent=name).opponent == name


@pytest.mark.parametrize('damage', ['absent', 'npz', 'meta.json'])
def test_verified_default_and_explicit_fail_closed(tmp_path, monkeypatch, damage):
    monkeypatch.setattr('catan_ai.parameter_planner.load_parameters', dict)
    monkeypatch.setattr('catan_ai.value_arms_serving.load_arm', lambda arm: None)
    monkeypatch.setattr(hs, 'CHECKPOINTS', tmp_path)
    if damage != 'absent':
        for stem, _, _ in hs.RELEASES.values():
            for ext in ['npz', 'meta.json']:
                (tmp_path / f'{stem}.{ext}').write_bytes(b'bad' if ext == damage else b'dummy')
    assert served() == (T12S, '158k and original hybrids unavailable')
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
        assert served()[0] == name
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
    assert served()[0] == T12S


def test_dependency_mismatch_stops_import(monkeypatch):
    hs._verify_dependencies()
    monkeypatch.setitem(hs.DEPENDENCIES, 'scripts/joint_rank.py', '0' * 64)
    with pytest.raises(ValueError, match='joint_rank'):
        hs._runtime(b'')


@pytest.fixture
def release_fixture(exports, monkeypatch, tmp_path):  # noqa: F811
    from catan_ai.openhex_tuned import OpenHexTunedP1T12sPlanner

    class StubPlanner(OpenHexTunedP1T12sPlanner):
        neural = True
        broken = False

        def __init__(self, rng, model, picker, read_history=None, net=None):
            super().__init__(rng, net)

        def choose(self, view, seat):
            if self.neural and self.broken:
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
    assert served() == (hs.ORIGINAL, '158k hybrid unavailable')
    gid = api.create_game(api.NewGame(seed=4, human_seat=1))['game_id']
    assert api.sessions.pop(gid).metadata['opponent'] == hs.ORIGINAL
    install(hs.ORIGINAL, b'changed')
    with pytest.raises(api.HTTPException) as exc:
        api.load_session(gid)
    assert exc.value.status_code == 409
    install(hs.ORIGINAL, b'bad model')
    assert served() == (T12S, '158k and original hybrids unavailable')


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
    assert [r['seat'] for r in session.trace if r.get('fallback') == T12S] == [1, 2, 3]
    planner.broken = False
    response = client.get(url)
    assert response.status_code == 200 and response.json() == state
    for seat, bot in api.sessions[gid].bots.items():
        assert not bot.neural and bot.rng.getstate() == session.bots[seat].rng.getstate()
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
    expected = make_policy(T12S, 5).choose(views[0], seat)

    def fail(*args):
        raise RuntimeError('injected prior failure')

    monkeypatch.setattr(type(hybrid), 'prior', fail)
    session = api.Session(game, (seat + 1) % 4, {seat: make_policy(hs.PRIMARY, 5)},
                          metadata={'opponent': hs.PRIMARY})
    # Stop immediately after the first transition.
    with pytest.raises(RuntimeError, match='decision cap'):
        api.advance_bots(session, decision_cap=1)
    assert session.trace[0]['fallback'] == T12S
    assert session.trace[0]['action'] == expected
