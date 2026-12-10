"""Regression and parity tests for fast TilesValueNet / ValueNetV2 forward pass and deepcopy."""
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from catan_ai.bots import make_policy
from catan_ai.engine import Game
from catan_ai.experiments import source_files
from catan_ai.parameter_planner import DEFAULT
from catan_ai.pv_search import VALUE_V2_B, ValueNetV2
from catan_ai import tiles_value as tv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'scripts'))
import pv2_data  # noqa: E402


@pytest.fixture(autouse=True)
def _temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def test_tiles_value_net_rejects_invalid_dtype():
    with pytest.raises(ValueError, match='unsupported TilesValueNet dtype'):
        tv.TilesValueNet(dtype='float16')
    with pytest.raises(ValueError, match='unsupported TilesValueNet dtype'):
        with tv.use_tiles_dtype('bfloat16'):
            pass


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_tiles_value_net_f64_exact_and_f32_parity_and_scoped_opt_in(monkeypatch):
    data = np.load(f'{tv.TILES_V1}.npz')
    px = data['parity_x']
    pl = data['parity_logit']

    net64 = tv.TilesValueNet(tv.TILES_V1)
    assert net64.dtype is np.float64
    got64 = net64.logits(px)
    assert got64.dtype == np.float64
    # Verify exact bitwise equality against naive un-transposed reference matmul.
    x = (np.asarray(px, dtype=np.float64) - net64.mean) / net64.sd
    tile, player, glob = tv.tokenize(np, x, net64.tidx)
    def ref_ln(h, name):
        mu = h.mean(-1, keepdims=True)
        var = ((h - mu) ** 2).mean(-1, keepdims=True)
        return (h - mu) / np.sqrt(var + tv.LN_EPS) * net64.w[f'{name}.weight'] + net64.w[f'{name}.bias']
    def ref_lin(h, name):
        return h @ net64.w[f'{name}.weight'].T + net64.w[f'{name}.bias']
    h = np.concatenate([ref_lin(tile, 'tile'), ref_lin(player, 'player'), ref_lin(glob, 'glob')[:, None]], 1) + net64.embed
    for i in range(tv.LAYERS):
        p = f'encoder.layers.{i}'
        hn = ref_ln(h, f'{p}.norm1')
        n, t, _ = hn.shape
        hd = tv.D // tv.HEADS
        qkv = hn @ net64.w[f'{p}.self_attn.in_proj_weight'].T + net64.w[f'{p}.self_attn.in_proj_bias']
        q, k, v = (qkv[..., j * tv.D:(j + 1) * tv.D].reshape(n, t, tv.HEADS, hd).transpose(0, 2, 1, 3) for j in range(3))
        s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        a = (s / s.sum(-1, keepdims=True)) @ v
        h = h + ref_lin(a.transpose(0, 2, 1, 3).reshape(n, t, tv.D), f'{p}.self_attn.out_proj')
        f = np.maximum(ref_lin(ref_ln(h, f'{p}.norm2'), f'{p}.linear1'), 0.)
        h = h + ref_lin(f, f'{p}.linear2')
    ref64 = ref_lin(ref_ln(h[:, -1], 'norm'), 'head')[:, 0]
    if net64._native_engine is None:
        assert np.array_equal(got64, ref64)
    else:
        assert np.array_equal(net64._numpy_forward_standardized(net64.standardize(px)), ref64)
        assert np.allclose(got64, ref64, atol=1e-12, rtol=1e-12)

    # Ambient environment variable must NOT bypass default float64 precision.
    monkeypatch.setenv('CATAN_TILES_DTYPE', 'float32')
    net_env = tv.load_tiles_value_net(tv.TILES_V1)
    assert net_env.dtype is np.float64
    assert np.array_equal(net_env.logits(px), got64)

    # Opt-in float32 via explicit kwarg or scoped use_tiles_dtype context manager.
    net32 = tv.TilesValueNet(tv.TILES_V1, dtype='float32')
    assert net32.dtype is np.float32
    got32 = net32.logits(px)
    assert got32.dtype == np.float32
    assert float(np.max(np.abs(got32 - pl))) < 1e-5
    assert float(np.max(np.abs(got32 - got64))) < 1e-5

    with tv.use_tiles_dtype('float32'):
        net32_scoped = tv.load_tiles_value_net(tv.TILES_V1)
        assert net32_scoped.dtype is np.float32
        assert np.array_equal(net32_scoped.logits(px), got32)
    assert tv.current_tiles_dtype() == 'float64'


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_deepcopy_tiles_bot_and_pv2_playout():
    bots = [make_policy('planner_pv2_tiles', i) for i in range(4)]
    copied = deepcopy(bots)
    for orig, copy in zip(bots, copied):
        assert copy is not orig
        assert copy.net is orig.net
        assert copy.rng is not orig.rng
    # Also verify pv2_data.playout works with TilesValueNet bots (previously crashed on self.np).
    game = Game.new(list('abcd'), 77)
    status = pv2_data.playout(game, bots, 0, [], 1, game.turn + 2)
    assert status in ('illegal', 'truncated', 'win', 'loss')


@pytest.mark.skipif(not VALUE_V2_B.with_suffix('.npz').exists(), reason='local resmlp weights missing')
def test_deepcopy_value_net_v2():
    net = ValueNetV2(VALUE_V2_B)
    assert deepcopy(net) is net


@pytest.mark.skipif(not tv.TILES_V1.with_suffix('.npz').exists(), reason='local tiles weights missing')
def test_cross_precision_resume_fails_closed(tmp_path):
    import rank_data
    import reencode_v2

    cfg = {
        'policy': 'planner_pv2_tiles',
        'max_turns': 10,
        'seeds': [100, 1],
        'decision_rate': 0.0,
        'candidates': 4,
        'playouts': 0,
        'value_points': ['end_turn'],
        'split': {'train': [100, 1]},
    }
    id64 = rank_data.run_identity(cfg)
    assert 'tiles_dtype' not in id64
    root = tmp_path / 'run64'
    rank_data.bind_manifest(root, id64)

    # Attempting to resume the float64 root with an explicit float32 config must fail closed.
    id32 = rank_data.run_identity(dict(cfg, tiles_dtype='float32'))
    assert id32['tiles_dtype'] == 'float32'
    assert id32['identity_sha256'] != id64['identity_sha256']
    with pytest.raises(ValueError, match='different producer/config/checkpoint'):
        rank_data.bind_manifest(root, id32)

    # Replaying a float64 record under an active float32 scope fails closed in reencode_v2.replay.
    rec_path = tmp_path / '100.json'
    rec_path.write_text(json.dumps({'seed': 100, 'identity': id64['identity_sha256'], 'value_rows': [], 'winner': 0}))
    with tv.use_tiles_dtype('float32'):
        with pytest.raises(ValueError, match='tiles_dtype'):
            reencode_v2.replay((100, str(rec_path), id64['identity_sha256'], 'end_turn', 1, 10,
                                'planner_pv2_tiles', 'float64'))


@pytest.mark.skipif(not (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').exists(), reason='local T9 weights missing')
def test_search_eval_cli_refuses_nondefault_precision_and_matches_live_net(tmp_path, monkeypatch):
    from catan_ai import search_eval
    from catan_ai import sim as sim_mod

    cfg = {
        'stage': 'diagnostic',
        'candidate': 'planner_pv2_tiles_va_t9',
        'control': 'planner_pv2_tiles_va_t9',
        'seeds_per_panel': 1,
        'max_turns': 10,
        'requires_search': False,
        'gates': {
            'maximum_match_truncations': 4,
            'minimum_paired_win_lift': -1.0,
            'maximum_p95_decision_seconds': 10.0,
        },
        'panels': [{'name': 'self', 'seed': 3400000, 'opponents': ['planner_pv2_tiles_va_t9'] * 3}],
    }

    # 1. Declaring tiles_dtype: float32 in a DEV/eval config is refused at the CLI entry point before any journal write.
    cfg_f32 = tmp_path / 'dev_f32.json'
    cfg_f32.write_text(json.dumps({**cfg, 'tiles_dtype': 'float32'}))
    out_f32 = tmp_path / 'out_f32.json'
    with pytest.raises(ValueError, match='search_eval requires float64'):
        search_eval.main(['--config', str(cfg_f32), '--output', str(out_f32)])
    assert not out_f32.with_suffix('.jsonl').exists()

    # 2. Running the CLI under an active float32 scope is also refused before any journal write.
    cfg_f64 = tmp_path / 'dev_f64.json'
    cfg_f64.write_text(json.dumps(cfg))
    out_scoped = tmp_path / 'out_scoped.json'
    with tv.use_tiles_dtype('float32'):
        with pytest.raises(ValueError, match='search_eval requires float64'):
            search_eval.main(['--config', str(cfg_f64), '--output', str(out_scoped)])
    assert not out_scoped.with_suffix('.jsonl').exists()

    # 3. Normal CLI entry point (even with CATAN_TILES_DTYPE=float32 in env) writes float64 journal and constructs float64 live T9 net.
    monkeypatch.setenv('CATAN_TILES_DTYPE', 'float32')
    observed_dtypes = []
    orig_make_policy = sim_mod.make_policy

    class _StopAfterFirstPolicy(RuntimeError):
        pass

    def spy_make_policy(name, seed):
        bot = orig_make_policy(name, seed)
        if hasattr(bot, 'net') and hasattr(bot.net, 'dtype_name'):
            observed_dtypes.append((name, bot.net.dtype_name, bot.net.dtype))
            raise _StopAfterFirstPolicy()
        return bot

    monkeypatch.setattr(sim_mod, 'make_policy', spy_make_policy)
    out_live = tmp_path / 'out_live.json'
    with pytest.raises(_StopAfterFirstPolicy):
        search_eval.main(['--config', str(cfg_f64), '--output', str(out_live)])

    journal = out_live.with_suffix('.jsonl')
    assert journal.exists()
    header = json.loads(journal.read_text().splitlines()[0])['identity']
    assert header['config'].get('tiles_dtype', 'float64') == 'float64'
    assert 'checkpoint' not in header
    assert observed_dtypes == [('planner_pv2_tiles_va_t9', 'float64', np.float64)]

