"""The seat union (scripts/seats.py): every spec a committed declaration or the daemon names resolves to one value."""
from dataclasses import FrozenInstanceError
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

from scripts import openhex_daemon as daemon
from scripts import seats
from scripts.seats import C01VM, C02V, Closer, Fast, Look, Stock, Swap, parse
from scripts.value_swap_seat import PINS, PINS_V3, RELEASE_14, RELEASE_16, RELEASE_18

T15C, T16V3 = 'checkpoints/value-t15c', 'checkpoints/value-t16v3'


@pytest.mark.parametrize(('spec', 'seat'), [
    ('ours:planner_hybrid_158k', Stock('planner_hybrid_158k')),
    ('plugin:tools.openhex.decide_counted:make_r14_seat:checkpoints/u158', Stock('planner_hybrid_158k_d12')),
    (f'plugin:scripts.value_swap_seat:make_r15_seat:{T15C}', Swap(T15C, RELEASE_14)),
    (f'plugin:scripts.value_swap_seat:make_r15_ta_value_seat:{T15C}', Swap(T15C, RELEASE_16)),
    (f'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:{T15C}', Swap(T15C, RELEASE_18)),
    (f'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:{T16V3}', Fast(T16V3)),
    (f'plugin:scripts.vpto_perf_record_priors:make_r16_vp_to_v3_record_seat:{T16V3}', Fast(T16V3, full_prior=True)),
    (f'plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:{C01VM}', Closer(C01VM)),
    (f'plugin:scripts.r20_closer_dc:make_r23_seat:{C02V}', Closer(C02V, turn_net=True)),
    (f'plugin:scripts.lookahead:make_r23_look_seat:{C02V}', Look(C02V, turn_net=True)),
])
def test_a_spec_is_one_value(spec, seat):
    assert parse(spec) == seat


@pytest.mark.parametrize('spec', ['native:random', 'plugin:tools.openhex.goodsettler:make:uniform',
                                  'plugin:tools.openhex.catanrl:make'])
def test_somebody_elses_bot_is_not_ours(spec):
    assert parse(spec) is None


@pytest.mark.parametrize('spec', [
    'ours:planner_unknown', 'plugin:scripts.value_swap_seat:make_r15_seat',
    f'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:{T15C}',      # an encoder-v2 net on a v3 seat
    f'plugin:scripts.lookahead:make_r23_look_seat:{C01VM}'])
def test_our_factory_misused_refuses(spec):
    with pytest.raises(ValueError):
        parse(spec)


def test_a_seat_cannot_change_under_a_running_screen():
    with pytest.raises(FrozenInstanceError):
        Closer(C02V).turn_net = True


def test_every_ladder_release_names_a_pinned_net():
    stems = {r.seat.stem for r in daemon.RELEASES.values() if not isinstance(r.seat, Stock)}
    assert stems <= set(PINS) | set(PINS_V3)
    assert daemon.LADDER_RELEASE in daemon.RELEASES
    assert {name for name, r in daemon.RELEASES.items() if not r.counted} == {'r13', 't9'}


def test_the_served_release_record():
    net = daemon.value_net(daemon.RELEASES['r24'].seat)
    assert (net['stem'], net['value_arm'], net['npz_sha256']) == (C02V, 'c02v', PINS_V3[C02V][1])
    assert (net['encoder'], net['trade_answers'], net['trade_offers'], net['placement']) == ('v3', *['value'] * 3)
    assert {'closer_dc', 'turn_net', 'lookahead'} <= set(net)
    assert daemon.value_net(daemon.RELEASES['r14'].seat) is None
    assert set(daemon.value_net(daemon.RELEASES['r15'].seat)) == {'stem', 'value_arm', 'npz_sha256'}


def test_committed_declarations_resolve_or_name_a_retired_seat():
    """A committed declaration stays readable: each spec parses, is another bot's, or was retired with its screen."""
    retired = set()
    for path in (ROOT / 'experiments').glob('*.json'):
        for matchup in json.loads(path.read_text()).get('matchups') or []:
            for spec in {matchup.get('candidate'), *matchup.get('opponents', [])} - {None}:
                try:
                    seats.parse(spec)
                except ValueError:
                    retired.add(spec)
    assert all(spec.startswith('ours:') for spec in retired), sorted(retired)
