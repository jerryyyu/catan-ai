"""Row 13 serving and the pinned T12s fallback."""
import hashlib
import json
from pathlib import Path

import pytest

from catan_ai import api, hybrid_serving as hs
from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND

ROOT = Path(__file__).resolve().parents[1]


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
