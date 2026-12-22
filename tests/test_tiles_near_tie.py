"""The opt-in float32/float64 near-tie rule of the arena tiles qualification (scripts/openhex_arena._near_tie_policy,
scripts/tiles_near_tie.near_tie / judge; rule to-offer-near-tie-v1).

* strict by default: without ``tiles_qualification.near_tie`` any differing seed refuses and nothing is probed;
* opted in, a differing seed passes only when the probe accepts its first divergence, and the record is sealed;
* a real divergence (a flipped term >= 1e-6 in either precision) refuses; more differing seeds than the cap refuse;
* the judge accepts an exact tie and the seed-19704098 case (c01v-gs-dev's first preflight) and refuses a real gap;
* only c01v-gs-dev and loop v2's two search declarations opt in, the latter at 1e-6 and one of eight games."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import openhex_arena as cli  # noqa: E402
from scripts import tiles_near_tie as fast  # noqa: E402
from tools.openhex.arena import AdmissionRefused  # noqa: E402

SPEC = f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:checkpoints/value-t16v3'
SEED = 19704096


def _config(near_tie=None, games=8):
    q = {'seed': SEED, 'games': games}
    if near_tie is not None:
        q['near_tie'] = near_tie
    return {'role': 'dev', 'tiles_dtype': 'float32', 'tiles_accel': True, 'tiles_qualification': q,
            'matchups': [{'name': 'a', 'candidate': SPEC, 'opponents': ['plugin:x:y:z'] * 3}]}


def _trace(differ):
    def trace(policy, seed, games, dtype):
        return [f'{s}-{dtype}' if dtype == 'float32' and s in differ else f'{s}' for s in range(seed, seed + games)]
    return trace


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(cli, '_accel_binary', lambda: {'tiles_binary': 'x.so', 'tiles_binary_sha256': 'f' * 64})
    monkeypatch.setattr(cli, '_accel_binary_v3', lambda seats: {})
    monkeypatch.setattr(cli, '_attested', lambda policy: object())
    monkeypatch.setattr('catan_ai.arena_tiles.identity', lambda bot: {'tiles': 'float32'})
    calls = []

    def probe(accepted):
        def near_tie(policy, seed, tolerance):
            calls.append((policy, seed, tolerance))
            return {'seed': seed, 'accepted': accepted, 'margins': [{'float64': 1e-9, 'float32': -3e-9}]}
        monkeypatch.setattr(cli, 'near_tie', near_tie)
    return calls, probe


ENV = {'CATAN_TILES_ACCEL': '1'}


def test_strict_by_default_refuses_without_probing(stubbed):
    calls, probe = stubbed
    probe(True)
    with pytest.raises(AdmissionRefused, match=str(SEED + 2)):
        cli.bind_tiles(_config(), environ=dict(ENV), trace=_trace({SEED + 2}))
    assert calls == []


def test_opted_in_accepted_near_tie_passes_and_is_sealed(stubbed):
    calls, probe = stubbed
    probe(True)
    record = cli.bind_tiles(_config({'tolerance': 1e-6, 'max_games': 1}), environ=dict(ENV), trace=_trace({SEED + 2}))
    q = record['qualification'][SPEC]
    assert q['pass'] and q['differing_seeds'] == [SEED + 2] and q['near_ties'][0]['seed'] == SEED + 2
    assert calls == [(SPEC, SEED + 2, 1e-6)]


def test_real_divergence_refuses(stubbed):
    _, probe = stubbed
    probe(False)
    with pytest.raises(AdmissionRefused, match='differ'):
        cli.bind_tiles(_config({'tolerance': 1e-6, 'max_games': 1}), environ=dict(ENV), trace=_trace({SEED + 2}))


def test_cap_refuses_without_probing(stubbed):
    calls, probe = stubbed
    probe(True)
    with pytest.raises(AdmissionRefused, match='differ'):
        cli.bind_tiles(_config({'tolerance': 1e-6, 'max_games': 1}), environ=dict(ENV),
                       trace=_trace({SEED + 1, SEED + 5}))
    assert calls == []


@pytest.mark.parametrize('spec', [{'tolerance': 1e-5, 'max_games': 1}, {'tolerance': 0.0, 'max_games': 1},
                                  {'tolerance': 1e-6, 'max_games': 2}, {'tolerance': 1e-6, 'max_games': 0},
                                  {'tolerance': 1e-6}, {'tolerance': 1e-6, 'max_games': 1, 'x': 1}, True, [1e-6, 1]])
def test_opt_in_bounds(stubbed, spec):
    with pytest.raises(AdmissionRefused, match='near_tie'):
        cli.bind_tiles(_config(spec), environ=dict(ENV), trace=_trace(set()))


def _offer(rec, give, get):
    return {'type': 'offer_trade', 'recipient': rec, 'give': give, 'receive': {get: 1}}


OTHER = _offer(1, {'ore': 2}, 'brick')
TIE = _offer(2, {'brick': 1}, 'lumber')
END = {'type': 'end_turn'}


def _judge(ours64, ours32, theirs64=-2.5e-5, theirs32=-2.5e-5, acts=None):
    tables = {'float64': [(OTHER, 4.1e-6, 8.4e-2), (TIE, ours64, theirs64)],
              'float32': [(OTHER, 4.1e-6, 8.4e-2), (TIE, ours32, theirs32)]}
    return fast.judge({'accepted': False}, acts or {'float64': TIE, 'float32': END}, tables, 1e-6, 0.0)


def test_judge_accepts_the_seed_19704098_case():
    # c01v-gs-dev first preflight (2026-12-19): seed 19704098, decision 543, turn 55, seat 3; float64 offers
    # brick->lumber to seat 2, float32 ends the turn.
    out = _judge(9.534418e-10, -2.781418e-09, -2.511852e-05, -2.511728e-05)
    assert out['accepted'] and [m['term'] for m in out['margins']] == ['our_gain_minus_margin']


def test_judge_accepts_an_exact_tie():
    assert _judge(0.0 + 1e-300, 0.0)['accepted']


def test_judge_refuses_a_real_divergence():
    assert not _judge(2e-6, -1e-9)['accepted']
    assert not _judge(9e-10, -2e-9, acts={'float64': END, 'float32': {'type': 'roll'}})['accepted']
    assert not _judge(9e-10, -2e-9, acts={'float64': OTHER, 'float32': END})['accepted']


@pytest.mark.parametrize('move', [{'type': 'build_road', 'edge': 3}, {'type': 'build_settlement', 'vertex': 7},
                                  {'type': 'buy_development'}])
def test_judge_refuses_a_build_against_an_offer_in_both_directions(move):
    # Codex HOLD #624: the TO predicate only replaces end_turn; a build on the other side already diverged.
    assert not _judge(9.534418e-10, -2.781418e-09, acts={'float64': TIE, 'float32': move})['accepted']
    tables = {'float64': [(OTHER, 4.1e-6, 8.4e-2), (TIE, -2.781418e-09, -2.5e-5)],
              'float32': [(OTHER, 4.1e-6, 8.4e-2), (TIE, 9.534418e-10, -2.5e-5)]}
    out = fast.judge({'accepted': False}, {'float64': move, 'float32': TIE}, tables, 1e-6, 0.0)
    assert not out['accepted'] and 'end_turn' in out['reason']
    mirrored = fast.judge({'accepted': False}, {'float64': END, 'float32': TIE}, tables, 1e-6, 0.0)
    assert mirrored['accepted']


def test_only_the_reviewed_declarations_opt_in():
    opted = {p.name: json.loads(p.read_text())['tiles_qualification'] for p in (ROOT / 'experiments').glob('*.json')
             if 'near_tie' in (json.loads(p.read_text()).get('tiles_qualification') or {})}
    search = ['jpv2-search-p-gs.json', 'jpv2-search-w-gs.json']
    assert sorted(opted) == ['c01v-gs-dev.json', *search]   # stage 1, jpv2-alone-gs, stays strict
    for name in search:
        assert opted[name]['games'] == 8 and opted[name]['near_tie'] == {'tolerance': 1e-6, 'max_games': 1}
        assert cli._near_tie_policy(opted[name], 8) == (1e-6, 1)
