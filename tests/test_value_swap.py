"""Value-swap screen: opt-in seat (Release 13 with a swapped tiles value net), its float32 qualification in
bind_tiles, the t15c export pins and the predeclared config (no games here)."""
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import arena_tiles as at  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402
from tools.openhex.arena import AdmissionRefused  # noqa: E402

CONFIG = ROOT / 'experiments/value-swap-t15c-dev.json'
T15C = 'checkpoints/value-t15c'
SPEC = f'{cli.SWAP_PREFIX}{T15C}'
T12S_NPZ = 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e'


def _pin_copy(tmp_path, monkeypatch, src_stem, arm='t12s', pt='0' * 64):
    """Install ``src_stem``'s npz under tmp_path/checkpoints/c with a fresh meta, pinned as ``checkpoints/c``."""
    raw = (ROOT / f'{src_stem}.npz').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    meta = json.loads((ROOT / f'{src_stem}.meta.json').read_text())
    meta.update(npz_sha256=digest, pt_sha256=pt, value_arm=arm)
    meta_raw = json.dumps(meta).encode()
    (tmp_path / 'checkpoints').mkdir(exist_ok=True)
    (tmp_path / 'checkpoints/c.npz').write_bytes(raw)
    (tmp_path / 'checkpoints/c.meta.json').write_bytes(meta_raw)
    monkeypatch.setattr(seat, 'ROOT', tmp_path)
    monkeypatch.setattr(seat, 'PINS', {'checkpoints/c': (arm, digest, hashlib.sha256(meta_raw).hexdigest(), pt)})
    return digest


def test_pins_refuse_unpinned_and_changed_bytes(tmp_path, monkeypatch):
    raw = b'not really an npz'
    digest = hashlib.sha256(raw).hexdigest()
    meta = json.dumps(dict(npz_sha256=digest, pt_sha256='a' * 64, value_arm='x')).encode()
    (tmp_path / 'checkpoints').mkdir()
    (tmp_path / 'checkpoints/p.npz').write_bytes(raw)
    (tmp_path / 'checkpoints/p.meta.json').write_bytes(meta)
    monkeypatch.setattr(seat, 'ROOT', tmp_path)
    monkeypatch.setattr(seat, 'PINS', {'checkpoints/p': ('x', digest, hashlib.sha256(meta).hexdigest(), 'a' * 64)})
    assert seat.verify('checkpoints/p') == 'x'
    with pytest.raises(ValueError, match='unpinned'):
        seat.verify('checkpoints/u158')
    monkeypatch.setattr(seat, 'PINS', {'checkpoints/p': ('x', digest, hashlib.sha256(meta).hexdigest(), 'b' * 64)})
    with pytest.raises(ValueError, match='mismatch'):   # meta names another source .pt
        seat.verify('checkpoints/p')
    monkeypatch.setattr(seat, 'PINS', {'checkpoints/p': ('x', digest, hashlib.sha256(meta).hexdigest(), 'a' * 64)})
    (tmp_path / 'checkpoints/p.npz').write_bytes(raw + b'!')
    with pytest.raises(ValueError, match='mismatch'):
        seat.verify('checkpoints/p')


def test_seat_does_not_change_release_13():
    from catan_ai import hybrid_serving as hs
    from catan_ai.value_arms_serving import RELEASE_NPZ, T12_ARMS
    assert hs.PRIMARY == 'planner_hybrid_158k' and hs.RELEASES[hs.PRIMARY][0] == 'u158'
    assert RELEASE_NPZ['t12s'] == T12S_NPZ and T12_ARMS == {'t12s': seat.PINS['checkpoints/value_tiles_va_t12s'][3]}
    arm, npz, _, pt = seat.PINS[T15C]
    assert arm == 't15c' and npz not in RELEASE_NPZ.values() and pt not in T12_ARMS.values()
    for name, expected in hs.DEPENDENCIES.items():   # the seat and this screen pin no new dependency
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name


def test_t15c_meta_is_the_pinned_export():
    arm, npz, meta_sha, pt = seat.PINS[T15C]
    raw = (ROOT / f'{T15C}.meta.json').read_bytes()
    meta = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == meta_sha
    assert (meta['value_arm'], meta['npz_sha256'], meta['pt_sha256']) == (arm, npz, pt)
    assert meta['schema'] == 'catan-value-tiles-v1' and meta['arm'] == 'tiles' and meta['parity_max_abs_diff'] < 1e-5
    served = json.loads((ROOT / 'checkpoints/value_tiles_va_t12s.meta.json').read_text())
    assert meta['arrays'] == served['arrays'] and meta['probe'] == served['probe']   # same architecture and probe


def test_t15c_npz_matches_its_torch_logits():
    """The loader's parity probe (torch logits stored at export) holds at float64 and float32; with the source .pt
    installed locally, torch is also re-run on the probe."""
    pytest.importorskip('numpy')
    if not (ROOT / f'{T15C}.npz').exists():
        pytest.skip('local t15c export not installed')
    import numpy as np
    from catan_ai.tiles_value import load_tiles_value_net, use_tiles_dtype
    seat.verify(T15C)
    with np.load(ROOT / f'{T15C}.npz') as z:
        x, ref = z['parity_x'], z['parity_logit']
    for dtype, tol in (('float64', 1e-5), ('float32', 1e-4)):
        with use_tiles_dtype(dtype):
            got = np.asarray(load_tiles_value_net(ROOT / T15C).logits(list(x)), dtype=np.float64)
        assert np.abs(got - ref).max() < tol, dtype
    pt = ROOT / 'runs/value-swap-src/t15c.pt'
    if pt.exists():
        torch = pytest.importorskip('torch')
        sys.path.insert(0, str(ROOT / 'scripts'))
        import export_tiles_npz as ex
        assert hashlib.sha256(pt.read_bytes()).hexdigest() == seat.PINS[T15C][3]
        net, ckpt = ex.load_torch_net(torch, pt)
        assert np.abs(ex.torch_logits(torch, net, ckpt, x) - ref).max() < 1e-9


def test_seat_refuses_float32_without_accelerate(monkeypatch):
    monkeypatch.setenv(at.ENV, 'float32')
    monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    with pytest.raises(ValueError, match='CATAN_TILES_ACCEL'):
        seat.make_planner(T15C, random.Random(0))


def test_game_id_inverts_every_arena_slot():
    from tools.openhex.arena import participant_seed
    for s in (16400000, 16401023):
        for rotation in range(4):
            for slot in range(4):
                assert seat.game_id(participant_seed(s, rotation, slot), 'red') == f'arena-{s}-r{rotation}-red'


# ------------------------------------------------------------------------------------------------ bind_tiles
class _Net:
    def __init__(self, dtype='float32', accel=True):
        self.dtype_name = dtype
        self._native_engine = object() if accel else None


class _Bot:
    def __init__(self, tiles=('float32', True)):
        self.net, self.setup_net = _Net(*tiles), _Net()


DECLARED = {'role': 'dev', 'tiles_dtype': 'float32', 'tiles_accel': True,
            'tiles_qualification': {'seed': 16404096, 'games': 2},
            'matchups': [{'name': 'a', 'candidate': SPEC, 'opponents': ['ours:ctl', 'plugin:x:y:z', 'ours:ctl']}]}


@pytest.fixture
def accel(monkeypatch):
    monkeypatch.setattr(cli, '_accel_binary', lambda: {'tiles_binary': 'x.so', 'tiles_binary_sha256': 'f' * 64})
    monkeypatch.setattr('catan_ai.bots.make_policy', lambda name, seed: _Bot())
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: _Bot())


def test_bind_tiles_qualifies_and_attests_the_swapped_seat(accel):
    env, calls = {'CATAN_TILES_ACCEL': '1'}, []

    def trace(policy, seed, games, dtype):
        calls.append((policy, dtype))
        return [f'{policy}-{s}' for s in range(seed, seed + games)]

    record = cli.bind_tiles(DECLARED, environ=env, trace=trace)
    assert sorted(calls) == sorted((p, d) for p in ('ctl', SPEC) for d in ('float64', 'float32'))
    assert set(record['qualification']) == {'ctl', SPEC} and all(q['pass'] for q in record['qualification'].values())
    assert record['identities'] == {'ctl': at.ACCEL_IDENTITY, SPEC: at.ACCEL_IDENTITY}


def test_bind_tiles_refuses_a_swapped_seat_trace_diff_or_float64_net(accel, monkeypatch):
    env = {'CATAN_TILES_ACCEL': '1'}

    def trace(policy, seed, games, dtype):
        out = [f'{policy}-{s}' for s in range(seed, seed + games)]
        return out[:1] + ['x'] if policy == SPEC and dtype == 'float32' else out

    with pytest.raises(AdmissionRefused, match='16404097'):
        cli.bind_tiles(DECLARED, environ=env, trace=trace)
    monkeypatch.setattr(seat, 'make_planner', lambda stem, rng, dtype=None, base=None: at.attest(_Bot(('float64', False))))
    with pytest.raises(AdmissionRefused, match='value_swap_seat'):
        cli.bind_tiles(DECLARED, environ=env, trace=lambda p, s, g, d: [str(i) for i in range(g)])
    assert at.ENV not in env


def test_traces_route_swapped_seats_to_the_seat(monkeypatch):
    got = []
    monkeypatch.setattr(seat, 'traces', lambda stem, s, g, d, base=None: got.append((stem, s, g, d, base)) or ['t'])
    assert cli._traces(SPEC, 5, 1, 'float32') == ['t'] and got == [(T15C, 5, 1, 'float32', seat.R13_BASE)]


# ------------------------------------------------------------------------------------------------ config
def test_config_is_a_predeclared_value_swap():
    from catan_ai.power import family_pass_probability
    from tools.openhex.arena import parse_seat
    cfg = json.loads(CONFIG.read_text())
    assert cfg['status'] in ('predeclared', 'ready') and cfg['role'] == 'dev' and cfg['kind'] == 'openhex-arena'
    assert cfg['multiplicity'] == 1 and cfg['analysis']['alpha'] == .05
    names = {x['name']: x for x in cfg['matchups']}
    for field, opp in (('crl', 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'),
                       ('prod', 'ours:planner_hybrid_158k')):
        arm, ctl = names[f'{field}-arm'], names[f'{field}-ctl']
        assert arm['opponents'] == ctl['opponents'] == [opp] * 3
        assert ctl['candidate'] == 'ours:planner_hybrid_158k' and arm['candidate'] == SPEC
        spec = parse_seat(arm['candidate'])
        assert (spec['module'], spec['factory']) == ('scripts.value_swap_seat', 'make')
    pin = cfg['artifacts']['value']
    assert pin['stem'] == T15C and seat.PINS[T15C][1:3] == (pin['npz_sha256'], pin['meta_sha256'])
    assert cli._swap_seats(cfg) == [SPEC]
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert gate['min_point'] == .015 and gate['min_lcb'] == 0 and gate['max_rejected'] == 0
    assert gate['max_p95_ms'] == 2000
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]
    rule = {'minimum_paired_win_lift': gate['min_point'], 'minimum_paired_lcb': gate['min_lcb']}
    prob, _, _ = family_pass_probability(gate['alternative'], gate['planning_sigma'], cfg['seeds'][1], rule,
                                         'paired_normal', 1, cfg['analysis']['variance_floor'], 1)
    assert prob >= cfg['power']['power'] and round(prob, 4) == cfg['power']['pass_probability_at_alternative']
    assert cfg['power']['alternative_effect'] == gate['alternative'] > gate['min_point']
    assert cfg['tiles_dtype'] == 'float32' and cfg['tiles_accel'] is True
    q, (lo, n) = cfg['tiles_qualification'], cfg['seeds']
    assert q['games'] >= 1 and not lo <= q['seed'] < lo + 4 * n


def test_config_seeds_are_fresh_in_this_tree():
    cfg = json.loads(CONFIG.read_text())
    lo, n = cfg['seeds']
    hi = max(lo + 4 * n - 1, cfg['tiles_qualification']['seed'] + cfg['tiles_qualification']['games'] - 1)
    out = subprocess.run([sys.executable, str(ROOT / 'scripts/check_seed_blocks.py'), str(lo), str(hi),
                          '--tree', str(ROOT), '--self', CONFIG.name], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


# ------------------------------------------------------------------------------------------------ identity
def test_seat_with_t12s_bytes_decides_like_release_13(tmp_path, monkeypatch):
    """Pin a copy of the served T12s export as the swapped net: every decision equals the served Release 13."""
    pytest.importorskip('torch')
    from catan_ai import hybrid_serving as hs
    for name in ('u158.npz', 'value_tiles_va_t12s.npz', 'value_tiles_va_p1.npz'):
        if not (hs.CHECKPOINTS / name).exists():
            pytest.skip(f'local {name} not installed')
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    try:
        select_parameter_checkpoint()
        served = [hs.make_hybrid(hs.PRIMARY, random.Random(40 + i)) for i in range(4)]
    except ValueError as exc:
        pytest.skip(f'Release 13 unavailable here ({exc})')
    _pin_copy(tmp_path, monkeypatch, 'checkpoints/value_tiles_va_t12s')
    swapped = [seat.make_planner('checkpoints/c', random.Random(40 + i)) for i in range(4)]
    assert all(type(a) is type(b) and a.cfg == b.cfg and a.read_history is None for a, b in zip(swapped, served))
    assert all(a.net is not b.net and a.net.meta['npz_sha256'] == T12S_NPZ for a, b in zip(swapped, served))
    assert swapped[0].admission_identity()['value_npz_sha256'] == T12S_NPZ

    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    game, checked = Game.new(list('abcd'), 31), 0
    for _ in range(400):
        if game.winner is not None:
            break
        actor = game.current
        view = Observation.for_policy(game, actor, served[actor])
        action = served[actor].choose(view, actor)
        assert swapped[actor].choose(Observation.for_policy(game, actor, swapped[actor]), actor) == action
        checked += game.phase == 'actions'
        game.apply(actor, action)
    assert checked >= 20


def test_seat_with_t15c_changes_only_the_value_net():
    pytest.importorskip('torch')
    if not (ROOT / f'{T15C}.npz').exists() or not (ROOT / 'checkpoints/u158.npz').exists():
        pytest.skip('local exports not installed')
    from catan_ai import hybrid_serving as hs
    try:
        bot = seat.make_planner(T15C, random.Random(0))
        served = hs.make_hybrid(hs.PRIMARY, random.Random(0))
    except ValueError as exc:
        pytest.skip(f'Release 13 unavailable here ({exc})')
    ident = bot.admission_identity()
    assert ident['value_arm'] == 't15c' and ident['value_npz_sha256'] == seat.PINS[T15C][1]
    assert bot.setup_net.meta['npz_sha256'] == served.setup_net.meta['npz_sha256']
    assert bot.model is served.model and bot.joint_sha256 == served.joint_sha256 and bot.cfg == served.cfg
