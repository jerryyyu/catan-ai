"""Declared float32 Accelerate tiles precision for OpenHex arena configs (catan_ai.arena_tiles,
scripts/openhex_arena.bind_tiles): non-declaring configs unchanged, declaring configs fail closed, the matched
float64/float32 trace qualification passes and refuses as declared."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from catan_ai import arena_tiles as at  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from tools.openhex.arena import AdmissionRefused  # noqa: E402

DECLARED = {'role': 'dev', 'tiles_dtype': 'float32', 'tiles_accel': True,
            'tiles_qualification': {'seed': 16151024, 'games': 2},
            'matchups': [{'name': 'a', 'candidate': 'ours:cand', 'opponents': ['ours:ctl', 'plugin:x:y:z', 'ours:ctl']}]}


class Net:
    def __init__(self, dtype, accel):
        self.dtype_name = dtype
        self._native_engine = object() if accel else None


class Bot:
    def __init__(self, tiles=('float32', True), setup=('float32', True)):
        self.net = Net(*tiles) if tiles else None
        self.setup_net = Net(*setup) if setup else None


def same(policy, seed, games, dtype):
    return [f'{policy}-{s}' for s in range(seed, seed + games)]


@pytest.fixture
def accel(monkeypatch):
    monkeypatch.setattr(cli, '_accel_binary', lambda: {'tiles_binary': 'x.so', 'tiles_binary_sha256': 'f' * 64})
    monkeypatch.setattr('catan_ai.bots.make_policy', lambda name, seed: Bot())


# ------------------------------------------------------------------------------------------------ unchanged
def test_non_declaring_config_is_unchanged_and_clears_a_stale_binding():
    env = {at.ENV: 'float32', 'CATAN_TILES_ACCEL': '1'}
    assert cli.bind_tiles({'role': 'dev', 'matchups': []}, environ=env) is None
    assert at.ENV not in env
    assert at.bound_dtype({}) is None and at.bound_dtype({'CATAN_TILES_ACCEL': '1'}) is None


def test_make_policy_without_a_binding_builds_float64(monkeypatch):
    monkeypatch.delenv(at.ENV, raising=False)
    from catan_ai.bots import make_policy
    from catan_ai.tiles_value import current_tiles_dtype
    assert current_tiles_dtype() == 'float64'
    make_policy('random', 0)   # no nets, no attestation without a declaration


# ------------------------------------------------------------------------------------------------ fail closed
@pytest.mark.parametrize('drop', ['tiles_dtype', 'tiles_accel', 'tiles_qualification'])
def test_half_declared_config_refuses(drop, accel):
    cfg = {k: v for k, v in DECLARED.items() if k != drop}
    with pytest.raises(AdmissionRefused):
        cli.bind_tiles(cfg, environ={'CATAN_TILES_ACCEL': '1'}, trace=same)


def test_declared_float64_or_non_dev_refuses(accel):
    for cfg in ({**DECLARED, 'tiles_dtype': 'float64'}, {**DECLARED, 'role': 'ladder'}):
        with pytest.raises(AdmissionRefused):
            cli.bind_tiles(cfg, environ={'CATAN_TILES_ACCEL': '1'}, trace=same)


def test_declared_config_refuses_without_the_accel_flag(accel):
    env = {}
    with pytest.raises(AdmissionRefused, match='CATAN_TILES_ACCEL'):
        cli.bind_tiles(DECLARED, environ=env, trace=same)
    assert at.ENV not in env


@pytest.mark.parametrize('bot', [Bot(tiles=('float64', False)), Bot(setup=('float64', False)),
                                 Bot(tiles=('float32', False)), Bot(setup=None), Bot(tiles=None)])
def test_attest_refuses_any_net_not_float32_accelerate(bot):
    with pytest.raises(ValueError):
        at.attest(bot)


def test_attest_accepts_float32_accelerate_on_both_nets():
    bot = Bot()
    assert at.attest(bot) is bot and at.identity(bot) == at.ACCEL_IDENTITY


def test_declared_config_refuses_a_float64_seat(monkeypatch, accel):
    monkeypatch.setattr('catan_ai.bots.make_policy', lambda name, seed: Bot(setup=('float64', False)))
    env = {'CATAN_TILES_ACCEL': '1'}
    with pytest.raises(AdmissionRefused, match='ours:'):
        cli.bind_tiles(DECLARED, environ=env, trace=same)
    assert at.ENV not in env


def test_bound_dtype_needs_float32_and_the_accel_flag():
    assert at.bound_dtype({at.ENV: 'float32', 'CATAN_TILES_ACCEL': '1'}) == 'float32'
    with pytest.raises(ValueError):
        at.bound_dtype({at.ENV: 'float32'})
    with pytest.raises(ValueError):
        at.bound_dtype({at.ENV: 'float64', 'CATAN_TILES_ACCEL': '1'})


def test_bound_make_policy_refuses_a_policy_without_float32_nets(monkeypatch):
    monkeypatch.setenv(at.ENV, 'float32')
    monkeypatch.setenv('CATAN_TILES_ACCEL', '1')
    from catan_ai.bots import make_policy
    with pytest.raises(ValueError, match='float32 Accelerate'):
        make_policy('random', 0)


# ------------------------------------------------------------------------------------------------ qualification
def test_qualification_passes_on_identical_traces_and_binds(accel):
    env = {'CATAN_TILES_ACCEL': '1'}
    calls = []

    def trace(policy, seed, games, dtype):
        calls.append((policy, dtype))
        return same(policy, seed, games, dtype)

    record = cli.bind_tiles(DECLARED, environ=env, trace=trace)
    assert env[at.ENV] == 'float32'
    assert sorted(calls) == sorted([(p, d) for p in ('cand', 'ctl') for d in ('float64', 'float32')])
    assert record['tiles_dtype'] == 'float32' and record['tiles_accel'] is True
    assert set(record['qualification']) == {'cand', 'ctl'}
    assert all(q['pass'] and q['float64_sha256'] == q['float32_sha256'] for q in record['qualification'].values())
    assert record['identities'] == {'cand': at.ACCEL_IDENTITY, 'ctl': at.ACCEL_IDENTITY}
    assert record['tiles_binary_sha256'] == 'f' * 64


def test_qualification_refuses_on_any_differing_trace(accel):
    env = {'CATAN_TILES_ACCEL': '1'}

    def trace(policy, seed, games, dtype):
        out = same(policy, seed, games, dtype)
        if policy == 'ctl' and dtype == 'float32':
            out[1] += 'x'
        return out

    with pytest.raises(AdmissionRefused, match='16151025'):
        cli.bind_tiles(DECLARED, environ=env, trace=trace)
    assert at.ENV not in env
