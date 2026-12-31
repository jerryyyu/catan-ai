"""Declared float32 Accelerate tiles precision for OpenHex arena configs (catan_ai.arena_tiles,
scripts/openhex_arena.bind_tiles): non-declaring configs unchanged, declaring configs fail closed, the matched
float64/float32 trace qualification passes and refuses as declared."""

import pytest


from catan_ai import arena_tiles as at
from scripts import openhex_arena as cli
from tools.openhex.arena import AdmissionRefused

CAND, CTL = 'planner_hybrid_158k', 'planner_pv2_tiles_va_t9'
DECLARED = {'role': 'dev', 'tiles_dtype': 'float32', 'tiles_accel': True,
            'tiles_qualification': {'seed': 16151024, 'games': 2},
            'matchups': [{'name': 'a', 'candidate': 'ours:planner_hybrid_158k', 'opponents': ['ours:planner_pv2_tiles_va_t9', 'plugin:x:y:z', 'ours:planner_pv2_tiles_va_t9']}]}


class Net:
    def __init__(self, dtype, accel):
        self.dtype_name = dtype
        self._native_engine = object() if accel else None


class Bot:
    def __init__(self, tiles=('float32', True), setup=('float32', True)):
        self.net = Net(*tiles) if tiles else None
        self.setup_net = Net(*setup) if setup else None


def same(seat, seed, games, dtype):
    return [f'{seat.policy}-{s}' for s in range(seed, seed + games)]


@pytest.fixture
def accel(monkeypatch):
    monkeypatch.setattr(cli, '_accel_binary', lambda: {'tiles_binary': 'x.so', 'tiles_binary_sha256': 'f' * 64})
    monkeypatch.setattr(cli, 'build', lambda seat, seed: Bot())
    monkeypatch.setattr(cli, 'traces', same)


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
        cli.bind_tiles(cfg, environ={'CATAN_TILES_ACCEL': '1'})


def test_declared_float64_or_non_dev_refuses(accel):
    for cfg in ({**DECLARED, 'tiles_dtype': 'float64'}, {**DECLARED, 'role': 'ladder'}):
        with pytest.raises(AdmissionRefused):
            cli.bind_tiles(cfg, environ={'CATAN_TILES_ACCEL': '1'})


def test_declared_config_refuses_without_the_accel_flag(accel):
    env = {}
    with pytest.raises(AdmissionRefused, match='CATAN_TILES_ACCEL'):
        cli.bind_tiles(DECLARED, environ=env)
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
    monkeypatch.setattr(cli, 'build', lambda seat, seed: Bot(setup=('float64', False)))
    env = {'CATAN_TILES_ACCEL': '1'}
    with pytest.raises(AdmissionRefused, match=CAND):
        cli.bind_tiles(DECLARED, environ=env)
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
def test_qualification_passes_on_identical_traces_and_binds(accel, monkeypatch):
    env = {'CATAN_TILES_ACCEL': '1'}
    calls = []

    def trace(seat, seed, games, dtype):
        calls.append((seat.policy, dtype))
        return same(seat, seed, games, dtype)

    monkeypatch.setattr(cli, 'traces', trace)
    record = cli.bind_tiles(DECLARED, environ=env)
    assert env[at.ENV] == 'float32'
    assert sorted(calls) == sorted([(p, d) for p in (CAND, CTL) for d in ('float64', 'float32')])
    assert record['tiles_dtype'] == 'float32' and record['tiles_accel'] is True
    assert set(record['qualification']) == {CAND, CTL}
    assert all(q['pass'] and q['float64_sha256'] == q['float32_sha256'] for q in record['qualification'].values())
    assert record['identities'] == {CAND: at.ACCEL_IDENTITY, CTL: at.ACCEL_IDENTITY}
    assert record['tiles_binary_sha256'] == 'f' * 64


def test_qualification_refuses_on_any_differing_trace(accel, monkeypatch):
    env = {'CATAN_TILES_ACCEL': '1'}

    def trace(seat, seed, games, dtype):
        out = same(seat, seed, games, dtype)
        if seat.policy == CTL and dtype == 'float32':
            out[1] += 'x'
        return out

    monkeypatch.setattr(cli, 'traces', trace)
    with pytest.raises(AdmissionRefused, match='16151025'):
        cli.bind_tiles(DECLARED, environ=env)
    assert at.ENV not in env
