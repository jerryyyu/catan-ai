"""The solo server's ladder (``catan_ai.serving``): each missing or altered file drops new games one visible rung, is
refused by name, and never lets a saved game continue on other weights. Runs on synthetic exports."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
from fastapi.testclient import TestClient

from catan_ai import api, hybrid_serving, openhex_tuned, serving, tiles_value, value_arms_serving as arms
from catan_ai.bots import make_policy
from catan_ai.engine import BACKEND

CHECKPOINTS = Path(__file__).resolve().parents[1] / 'checkpoints'
RELEASED = dict(arms.RELEASE_NPZ)
T12S, ET, P1, T9, TILES, OFFERS, _, TACTICAL, _ = [rung.policy for rung in serving.LADDER[2:]]
MISSING = {rung.policy: rung.missing for rung in serving.LADDER}
pytestmark = [pytest.mark.usefixtures('exports'),
              pytest.mark.skipif(BACKEND != 'python', reason='the served binding is for the pure-Python engine')]


def write_synthetic_tiles(stem: Path, seed: int = 0, *, label: str) -> str:
    """Write <stem>.npz/.meta.json with the real array shapes and a matching parity probe."""
    meta = json.loads((CHECKPOINTS / f'{label}.meta.json').read_text())
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shape in meta['arrays'].items():
        if name.startswith('w:'):
            arrays[name] = rng.normal(0., .05, shape)
    arrays['mean'] = rng.normal(0., .1, meta['arrays']['mean'])
    arrays['sd'] = rng.uniform(.5, 1.5, meta['arrays']['sd'])
    arrays['tidx'] = np.asarray(tiles_value.tile_index(), dtype=np.int64)
    arrays['types'] = np.asarray([0] * tiles_value.N_TILES + [1] * tiles_value.N_PLAYERS + [2])
    arrays['parity_x'] = rng.normal(0., 1., (4, tiles_value.WIDTH))
    w = {k[2:]: v for k, v in arrays.items() if k.startswith('w:')}
    embed = w['pos'] + w['kind'][arrays['types']]
    net = tiles_value.TilesValueNet.from_arrays(w, arrays['mean'], arrays['sd'], arrays['tidx'], embed)
    arrays['parity_logit'] = net.logits(arrays['parity_x'])
    np.savez(f'{stem}.npz', **arrays)
    sha = hashlib.sha256(Path(f'{stem}.npz').read_bytes()).hexdigest()
    Path(f'{stem}.meta.json').write_text(json.dumps(dict(meta, npz_sha256=sha, source_run='synthetic test fixture')))
    return sha


@pytest.fixture
def exports(tmp_path, monkeypatch) -> dict[str, Path]:
    """Every tiles export present and released, no hybrid export, and records in a temporary directory."""
    monkeypatch.setenv('CATAN_PILOT_DIR', str(tmp_path / 'records'))
    monkeypatch.setattr(hybrid_serving, 'CHECKPOINTS', tmp_path / 'absent')
    monkeypatch.setattr(arms, 'CHECKPOINTS', tmp_path)
    monkeypatch.setattr(tiles_value, 'TILES_V1', tmp_path / 'value_tiles_v1')
    write_synthetic_tiles(tmp_path / 'value_tiles_v1', label='value_tiles_v1')
    for seed, arm in enumerate(RELEASED, 1):
        name = f'value_tiles_va_{arm}'
        monkeypatch.setitem(arms.RELEASE_NPZ, arm, write_synthetic_tiles(tmp_path / name, seed, label=name))
    api.sessions.clear()
    yield {'tiles': tmp_path / 'value_tiles_v1', **{arm: tmp_path / f'value_tiles_va_{arm}' for arm in RELEASED}}
    api.sessions.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


def bots(client):
    return client.get('/api/bots').json()


def new_game(client, **body):
    return client.post('/api/games', json={'seed': 4, **body})


def test_the_ladder_offered_to_the_browser(client):
    info = bots(client)
    assert (info['default'], info['served'], info['fallback_reason']) == (T12S, serving.SERVED, MISSING['planner_hybrid_205'])
    assert info['fallback_detail'] == ('ValueError: planner_hybrid_158k unavailable (FileNotFoundError), '
                                       'planner_hybrid_205 unavailable (FileNotFoundError)')
    assert [o['policy'] for o in info['opponents'] if not o['available']] == list(hybrid_serving.RELEASES)


def test_each_missing_file_drops_one_rung(client, exports, tmp_path, monkeypatch):
    """Take the requirements away from the top down. A game can always start, on the rung the picker names."""
    steps = [
        (lambda: Path(f"{exports['t12s']}.npz").unlink(), ET, T12S),
        (lambda: monkeypatch.setattr(openhex_tuned, 'ACCEPTANCE_TABLE', tmp_path / 'no-table.json'), P1, ET),
        (lambda: Path(f"{exports['p1']}.npz").unlink(), T9, P1),
        (lambda: Path(f"{exports['t9']}.npz").unlink(), TILES, T9),
        (lambda: Path(f"{exports['tiles']}.npz").unlink(), OFFERS, TILES),
        (lambda: monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(tmp_path / 'none.json')), TACTICAL, 'planner_parameter'),
    ]
    for remove, default, lost in steps:
        remove()
        info = bots(client)
        assert (info['default'], info['fallback_reason']) == (default, MISSING[lost])
        assert info['fallback_detail'] and str(tmp_path) not in json.dumps(info)     # no server path reaches a browser
        assert new_game(client).json()['opponent'] == default
        saved = len(list((tmp_path / 'records').glob('*.json')))
        assert new_game(client, opponent=lost).status_code == 503                    # asked for by name: refused
        assert len(list((tmp_path / 'records').glob('*.json'))) == saved


def test_t12s_does_not_need_the_t9_net_it_replaces(client, exports):
    Path(f"{exports['t9']}.npz").unlink()
    assert bots(client)['default'] == T12S
    assert new_game(client, opponent=ET).status_code == 503


@pytest.mark.parametrize(('arm', 'default'), [('t12s', ET), ('p1', T9), ('t9', T12S)])
@pytest.mark.parametrize('damage', ['corrupt', 'another checkpoint', 'another export'])
def test_only_the_released_bytes_play(client, exports, monkeypatch, arm, default, damage):
    stem, policy = exports[arm], {'t12s': T12S, 'p1': P1, 't9': T9}[arm]
    if damage == 'corrupt':
        raw = bytearray(Path(f'{stem}.npz').read_bytes())
        raw[-1] ^= 1
        Path(f'{stem}.npz').write_bytes(raw)
        why = 'do not match their metadata'
    elif damage == 'another checkpoint':
        monkeypatch.setitem(arms.RELEASE_NPZ, arm, write_synthetic_tiles(stem, 9, label='value_tiles_v1'))
        why = 'the gate scored'
    else:       # consistent and carrying the arm's own label, but not the released digest
        monkeypatch.setitem(arms.RELEASE_NPZ, arm, RELEASED[arm])
        why = 'is not the released export'
    assert bots(client)['default'] == default
    assert new_game(client, opponent=policy).status_code == 503
    with pytest.raises(ValueError, match=why):
        make_policy(policy, 1)


def test_a_net_is_parsed_once_not_once_per_request(client, monkeypatch):
    parsed, real = [], np.load
    monkeypatch.setattr(tiles_value, '_NET_CACHE', {})
    monkeypatch.setattr(np, 'load', lambda *a, **k: parsed.append(1) or real(*a, **k))
    for _ in range(3):
        bots(client)
    assert len(parsed) == 1 + len(RELEASED)


def test_without_numpy_the_economic_planner_plays(client, monkeypatch):
    monkeypatch.setitem(sys.modules, 'numpy', None)
    assert (bots(client)['default'], bots(client)['fallback_reason']) == (OFFERS, MISSING[TILES])


@pytest.mark.parametrize(('policy', 'nets'), [(T12S, ('t12s', 'p1')), (ET, ('t9', 'p1')), (P1, ('t9', 'p1')),
                                              (T9, ('t9',)), (TILES, ('tiles',))])
def test_a_saved_game_continues_only_on_its_own_weights(client, exports, monkeypatch, policy, nets):
    created = new_game(client, opponent=policy, human_seat=3).json()
    url, record = f"/api/games/{created['game_id']}", api.pilot_store.load(created['game_id'])
    keys = ('value_sha256', 'placement_sha256')
    digests = [hashlib.sha256(Path(f'{exports[net]}.npz').read_bytes()).hexdigest() for net in nets]
    assert [record.get(key) for key in keys] == digests + [None] * (2 - len(digests)) and record['trace']
    api.sessions.clear()
    assert client.get(url).json() == created['state']
    api.sessions.clear()
    other = write_synthetic_tiles(exports[nets[0]], 21, label=exports[nets[0]].name)
    if nets[0] in RELEASED:
        monkeypatch.setitem(arms.RELEASE_NPZ, nets[0], other)
    assert client.get(url).status_code == 409


def test_release_pins_are_the_committed_exports():
    for arm, digest in RELEASED.items():
        meta = json.loads((CHECKPOINTS / f'value_tiles_va_{arm}.meta.json').read_text())
        assert (meta['npz_sha256'], meta['pt_sha256'], meta['value_arm']) == (digest, arms.ARMS[arm], arm)


def test_public_detail_hides_server_paths():
    assert serving.public_detail("OSError: cannot read '/srv/catan/checkpoints/value_tiles_v1.npz' now") == \
        "OSError: cannot read 'value_tiles_v1.npz' now"
    assert serving.public_detail(None) is None


def test_the_acceptance_table_is_pinned(tmp_path, monkeypatch):
    table = tmp_path / 'table.json'
    table.write_bytes(openhex_tuned.ACCEPTANCE_TABLE.read_bytes() + b' ')
    openhex_tuned.load_acceptance()
    monkeypatch.setattr(openhex_tuned, 'ACCEPTANCE_TABLE', table)
    with pytest.raises(ValueError):
        openhex_tuned.load_acceptance()
