"""Opt-in float32 tiles value nets (t12s actions net, P1 setup net) against the float64 default.

The 2026-12-12 perf audit measured the float32 path (NumPy, or the native Accelerate kernel under
``CATAN_TILES_ACCEL=1`` on Cython) at up to 3.6x the float64 forward with identical decisions. These tests pin that:
logits within 1e-5, the same argmax on sampled decision menus, identical seeded self-play traces for the t12s policy
(its setup placements are the P1 net's), and an unchanged float64 default (dtype, kernel, bot identity and trace).
They skip without numpy or the released weights; the Accelerate cases also need a Cython build with Accelerate.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')

from catan_ai import tiles_value as tv  # noqa: E402
from catan_ai.engine import BACKEND, Game  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / 'checkpoints'
POLICY = 'planner_pv2_tiles_va_p1_oh_et_t12s'
ARMS = ('t12s', 'p1')
WEIGHTS = all((CK / f'value_tiles_va_{a}.npz').exists() for a in ('t9', 'p1', 't12s'))
needs_weights = pytest.mark.skipif(not WEIGHTS, reason='local T9 + P1 + t12s release weights absent')
# 4 seeded games (2690000-2690003) of the t12s policy on the float64 default; the 16-game release trace from the same
# seed is 8cbf601d... (docs/AI_POLICIES.md row 12). Float32 must reproduce it exactly.
TRACE_4 = '015f03f5b9469733318a0643409a25f4f9b2504a72745976eb7203cf48bc9cf0'


def _accel_available():
    if BACKEND != 'cython':
        return False
    try:
        from catan_ai import _tiles_accel
    except ImportError:
        return False
    return bool(_tiles_accel.HAS_ACCELERATE)


KERNELS = ['numpy', pytest.param('accelerate', marks=pytest.mark.skipif(
    not _accel_available(), reason='needs a Cython build with Apple Accelerate'))]


@pytest.fixture
def kernel(request, monkeypatch):
    if request.param == 'accelerate':
        monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    else:
        monkeypatch.delenv('CATAN_TILES_ACCEL', raising=False)
    return request.param


def _nets(arm):
    stem = CK / f'value_tiles_va_{arm}'
    return tv.load_tiles_value_net(stem, dtype='float64'), tv.load_tiles_value_net(stem, dtype='float32')


_MENUS = []


def _menus():
    """Afterstate rows of every legal action at sampled decisions of two seeded Tactical games (setup included)."""
    if _MENUS:
        return _MENUS
    from catan_ai.bots import make_policy
    from catan_ai.encoding import encode
    from catan_ai.observation import Observation
    for seed in (2690000, 2690001):
        game = Game.new([f'p{i}' for i in range(4)], seed)
        bots = [make_policy('tactical', seed * 17 + i + 1) for i in range(4)]
        step = 0
        while game.winner is None and game.turn < 400:
            seat = game.current
            obs = Observation.for_policy(game, seat, bots[seat])
            legal = list(obs.actions)
            if len(legal) > 1 and (game.phase.startswith('setup') or step % 7 == 0):
                rows = []
                for action in legal[:60]:
                    child = deepcopy(game)
                    child.apply(seat, action)
                    rows.append(encode(Observation.from_game(child, seat, include_events=False), child))
                _MENUS.append(rows)
            game.apply(seat, bots[seat].choose(obs, seat))
            step += 1
    return _MENUS


@needs_weights
@pytest.mark.parametrize('kernel', KERNELS, indirect=True)
@pytest.mark.parametrize('arm', ARMS)
def test_float32_logits_and_menu_argmax_match_float64(kernel, arm):
    net64, net32 = _nets(arm)
    assert net64.dtype_name == 'float64' and net64._native_engine is None
    assert net32.dtype_name == 'float32'
    assert (net32._native_engine is not None) == (kernel == 'accelerate')
    menus = _menus()
    assert len(menus) >= 40
    worst = 0.0
    for rows in menus:
        a, b = np.asarray(net64.logits(rows)), np.asarray(net32.logits(rows))
        worst = max(worst, float(np.abs(a - b).max()))
        assert int(np.argmax(a)) == int(np.argmax(b))
    assert worst < 1e-5


def _trace(games=4, dtype=None):
    from catan_ai.bots import make_policy
    from catan_ai.observation import Observation
    combined = hashlib.sha256()
    for seed in range(2690000, 2690000 + games):
        game = Game.new([f'{POLICY}-{i}' for i in range(4)], seed)
        with tv.use_tiles_dtype(dtype or 'float64'):
            bots = [make_policy(POLICY, seed * 17 + i + 1) for i in range(4)]
        assert all(b.net.dtype_name == (dtype or 'float64') == b.setup_net.dtype_name for b in bots)
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        combined.update(digest.digest())
    return combined.hexdigest(), bots[0]


def _require_policy():
    from catan_ai.bots import make_policy
    try:
        bot = make_policy(POLICY, 0)
    except ValueError as exc:  # e.g. no Cython-bound economic checkpoint in this checkout
        pytest.skip(f'{POLICY} does not load here: {exc}')
    if getattr(getattr(bot, 'net', None), 'meta', {}).get('value_arm') != 't12s':
        pytest.skip(f'{POLICY} did not load the t12s value net here')


@needs_weights
@pytest.mark.parametrize('kernel', KERNELS, indirect=True)
def test_float32_self_play_trace_equals_float64_default(kernel):
    _require_policy()
    sys.path.insert(0, str(ROOT / 'scripts'))
    from direct_shards import _loaded_bot_identity
    from trace_hash import float32_identity
    default, bot64 = _trace()
    assert default == TRACE_4
    f32, bot32 = _trace(dtype='float32')
    assert f32 == default
    expected = 'accelerate' if kernel == 'accelerate' else 'numpy'
    assert _loaded_bot_identity(bot32)['tiles_dtype'] == 'float32'  # producers already record the precision
    assert float32_identity(bot32) == {'tiles_dtype': 'float32', 'tiles_kernel': expected,
                                       'setup_dtype': 'float32', 'setup_kernel': expected}
    assert float32_identity(bot64) == {}
    # The default producer identity is unchanged.
    assert set(_loaded_bot_identity(bot64)) == {'checkpoint_sha256', 'value_net_sha256', 'tiles_dtype',
                                                'setup_net_sha256'}
    assert _loaded_bot_identity(bot64)['tiles_dtype'] == 'float64'


@needs_weights
def test_default_stays_float64_numpy_even_with_accel_requested(monkeypatch):
    assert tv.current_tiles_dtype() == 'float64'
    if _accel_available():
        monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    for arm in ARMS:
        stem = CK / f'value_tiles_va_{arm}'
        net = tv.load_tiles_value_net(stem)
        assert net.dtype_name == 'float64' and net._native_engine is None
        rows = [r for menu in _menus()[:8] for r in menu]
        reference = tv.TilesValueNet(stem, dtype='float64')
        assert np.asarray(net.logits(rows)).tobytes() == np.asarray(reference.logits(rows)).tobytes()
