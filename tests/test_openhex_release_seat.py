"""Release 14 is the default OpenHex ladder seat; Release 15 (Release 14 with the t15c value net), Release 16
(Release 15 with value-net trade answers), R16-VP (Release 16 with value-net placement), Release 18 (R16-VP with
value-net trade offers), Release 19 (Release 18 on the encoder-v3 value net t16v3), Release 20 (Release 19 on the
encoder-v3 value net c01vm), Release 21 (Release 20 + combo arm C) and Release 22 (Release 21 on the value net c02v) are
the opt-in ``--release r15`` / ``r16`` / ``r16vp`` / ``r18`` / ``r19`` / ``r20`` / ``r21`` / ``r22`` / ``r23`` / ``r24`` seats pending their
ladder bots; Release 14, 13 and T9 stay constructible for rollback."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

import openhex_daemon  # noqa: E402
from tools.openhex import decide_counted as dc  # noqa: E402
from tools.openhex.decide import POLICY, Bridge  # noqa: E402


def test_production_ladder_seat_is_release14():
    from catan_ai import bots, hybrid_serving as hs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r14'] == (dc.R14_POLICY, True) == ('planner_hybrid_158k_d12', True)
    assert bots.DEVCARD[dc.R14_POLICY] == 'D1+D2'
    # the arena's R14 seat runs the same policy on the same Release 13 stem
    assert dc.seat_policy('make_r14_seat', dc.R14_STEM) == dc.R14_POLICY
    # rollback seats: Release 13 is still hybrid_serving's pinned PRIMARY; T9 is the bridge default
    assert openhex_daemon.LADDER_SEATS['r13'] == (hs.PRIMARY, False) == ('planner_hybrid_158k', False)
    assert openhex_daemon.LADDER_SEATS['t9'] == (POLICY, False)
    assert hs.PRIMARY in hs.RELEASES and hs.RELEASES[hs.PRIMARY][0] == 'u158'


def test_release15_seat_is_release14_with_the_t15c_net():
    """``--release r15`` is the screened R15 arena seat: the R14 policy (counted, D1+D2) with the pinned t15c net.
    The default stays Release 14 until the Release 15 ladder bot is registered (Jerry, 2026-12-14)."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r15'] == (dc.R14_POLICY, True) == (vs.R14_BASE, True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r15'] == 'checkpoints/value-t15c'
    assert 'r15' not in openhex_daemon.LADDER_SWAP_BASE
    assert vs.FACTORY_BASES['make_r15_seat'] == dc.R14_POLICY
    assert openhex_daemon.value_net('r15') == {
        'stem': 'checkpoints/value-t15c', 'value_arm': 't15c',
        'npz_sha256': 'e4781540472d6ea5e830e7102cd00ebe7688455c78af0157fd9269680ebee5a9'}
    # the screened candidate's spec (experiments/r15-heldout.json) names the same factory and stem
    heldout = json.loads((ROOT / 'experiments' / 'r15-heldout.json').read_text())
    assert heldout['candidate'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t15c'
    assert heldout['artifacts']['value']['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]
    for release in ('r14', 'r13', 't9', None):
        assert openhex_daemon.seat_factory(release) is None and openhex_daemon.value_net(release) is None


def test_release16_seat_is_release15_with_value_net_trade_answers():
    """``--release r16`` is the screened R16 arena seat (experiments/r16-heldout.json, make_r15_ta_value_seat): the R15
    seat with every per-game policy built on the trade-answer value base. The default stays Release 14."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r16'] == openhex_daemon.LADDER_SEATS['r15'] == (dc.R14_POLICY, True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r16'] == 'checkpoints/value-t15c'
    assert openhex_daemon.LADDER_SWAP_BASE['r16'] == vs.FACTORY_BASES['make_r15_ta_value_seat']
    assert vs.TA_BASES[openhex_daemon.LADDER_SWAP_BASE['r16']] == 'value'
    assert openhex_daemon.value_net('r16') == {**openhex_daemon.value_net('r15'), 'trade_answers': 'value'}
    heldout = json.loads((ROOT / 'experiments' / 'r16-heldout.json').read_text())
    assert heldout['candidate'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r15_ta_value_seat:checkpoints/value-t15c'
    assert heldout['control'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r15_seat:checkpoints/value-t15c'
    assert heldout['artifacts']['value']['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]


def test_r16vp_seat_is_release16_with_value_net_placement():
    """``--release r16vp`` is the screened candidate of the value-placement held-out (experiments/vplace-heldout-r16.json,
    make_r16_vplace_seat): the R16 seat with every per-game policy built on the value-placement base. The default stays
    Release 14."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r16vp'] == openhex_daemon.LADDER_SEATS['r16'] == (dc.R14_POLICY, True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r16vp'] == 'checkpoints/value-t15c'
    assert openhex_daemon.LADDER_SWAP_BASE['r16vp'] == vs.FACTORY_BASES['make_r16_vplace_seat']
    assert vs.VPLACE_BASES[openhex_daemon.LADDER_SWAP_BASE['r16vp']] == openhex_daemon.LADDER_SWAP_BASE['r16']
    assert openhex_daemon.value_net('r16vp') == {**openhex_daemon.value_net('r16'), 'placement': 'value'}
    heldout = json.loads((ROOT / 'experiments' / 'vplace-heldout-r16.json').read_text())
    assert heldout['candidate'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r16_vplace_seat:checkpoints/value-t15c'
    assert heldout['control'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r15_ta_value_seat:checkpoints/value-t15c'
    assert heldout['matchups'][0]['candidate'] == heldout['candidate'].split(' ')[0]
    assert heldout['artifacts']['value']['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]


def test_release18_seat_is_r16vp_with_value_net_trade_offers():
    """``--release r18`` is the screened candidate of the stacking check (experiments/vp-to-stack.json,
    make_r16_vp_to_seat): the R16-VP seat with value-net trade offers (value_heuristics_r16 arm 'to'). Its control there
    was the R16-VP seat. The default stays Release 14, and every value-swap release shares the one t15c pin."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r18'] == openhex_daemon.LADDER_SEATS['r16vp'] == (dc.R14_POLICY, True)
    assert {release: stem for release, stem in openhex_daemon.LADDER_VALUE_SWAP.items()
            if release not in ('r19', 'r20', 'r21', 'r22', 'r23', 'r24')} == {
        'r15': 'checkpoints/value-t15c', 'r16': 'checkpoints/value-t15c', 'r16vp': 'checkpoints/value-t15c',
        'r18': 'checkpoints/value-t15c'}
    assert openhex_daemon.LADDER_SWAP_BASE['r16'] == vs.FACTORY_BASES['make_r15_ta_value_seat']
    assert openhex_daemon.LADDER_SWAP_BASE['r16vp'] == vs.FACTORY_BASES['make_r16_vplace_seat']
    assert openhex_daemon.LADDER_SWAP_BASE['r18'] == vs.FACTORY_BASES['make_r16_vp_to_seat']
    # the stacked base is vplace on the TO base, and the TO base is the R16 base with arm 'to'
    to_base = vs.STACK_BASES[openhex_daemon.LADDER_SWAP_BASE['r18']]
    assert to_base == vs.FACTORY_BASES['make_r16_vh_to_seat'] and vs.VH_BASES[to_base] == 'to'
    assert to_base.startswith(openhex_daemon.LADDER_SWAP_BASE['r16'])
    assert openhex_daemon.value_net('r18') == {**openhex_daemon.value_net('r16vp'), 'trade_offers': 'value'}
    stack = json.loads((ROOT / 'experiments' / 'vp-to-stack.json').read_text())
    assert stack['candidate'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c'
    assert stack['control'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r16_vplace_seat:checkpoints/value-t15c'
    assert stack['artifacts']['value']['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]


def test_release19_seat_is_release18_on_the_t16v3_net():
    """``--release r19`` is the candidate of the held-out #518 (experiments/v3-heldout-r18.json,
    make_r16_vp_to_v3_seat:checkpoints/value-t16v3): the Release 18 base with the encoder-v3 export t16v3 (PINS_V3) in
    place of t15c. Its control there was the Release 18 seat. Opt-in: the default stays Release 14."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    assert openhex_daemon.LADDER_SEATS['r19'] == openhex_daemon.LADDER_SEATS['r18'] == (dc.R14_POLICY, True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r19'] == 'checkpoints/value-t16v3'
    assert 'checkpoints/value-t16v3' in vs.PINS_V3 and 'checkpoints/value-t16v3' not in vs.PINS
    assert openhex_daemon.LADDER_SWAP_BASE['r19'] == vs.FACTORY_BASES['make_r16_vp_to_v3_seat']
    assert openhex_daemon.LADDER_SWAP_BASE['r19'] == openhex_daemon.LADDER_SWAP_BASE['r18']
    arm, npz_sha256, _, _ = vs.PINS_V3['checkpoints/value-t16v3']
    assert openhex_daemon.value_net('r19') == {**openhex_daemon.value_net('r18'), 'stem': 'checkpoints/value-t16v3',
                                               'value_arm': arm, 'npz_sha256': npz_sha256, 'encoder': 'v3'}
    assert arm == 't16v3' and 'encoder' not in openhex_daemon.value_net('r18')
    heldout = json.loads((ROOT / 'experiments' / 'v3-heldout-r18.json').read_text())
    assert heldout['candidate'].split(' ')[0] == \
        'plugin:scripts.value_swap_seat:make_r16_vp_to_v3_seat:checkpoints/value-t16v3'
    assert heldout['control'].split(' ')[0] == 'plugin:scripts.value_swap_seat:make_r16_vp_to_seat:checkpoints/value-t15c'
    pins = json.dumps(heldout['artifacts'])
    assert npz_sha256 in pins and vs.PINS['checkpoints/value-t15c'][1] in pins


C01VM_NPZ = '4d53cac20f6771eccc898867ff2ba6063ce3d7f3e0cbb646351f3e197e406fdd'
C02V_NPZ = '22a49b7c466c6a291b266f43d23d0abbcbe26ab9789a10c4e6ff9f94c32dc888'
T16V3_NPZ = 'eaee89ebbf4c752d225b81736cd5b0549e16aaef57bfa03895d2b4d0b65f27be'


def test_release19_seat_is_unchanged_by_release20():
    """Release 20 adds a seat; Release 19 keeps its exact seat, stem, pin, base and recorded value net."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_SEATS['r19'] == ('planner_hybrid_158k_d12', True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r19'] == 'checkpoints/value-t16v3'
    assert openhex_daemon.LADDER_SWAP_BASE['r19'] == 'planner_hybrid_158k_d12_ta_value_vh_to_vplace'
    assert vs.PINS_V3['checkpoints/value-t16v3'][:2] == ('t16v3', T16V3_NPZ)
    assert openhex_daemon.value_net('r19') == {
        'stem': 'checkpoints/value-t16v3', 'value_arm': 't16v3', 'npz_sha256': T16V3_NPZ, 'encoder': 'v3',
        'trade_answers': 'value', 'trade_offers': 'value', 'placement': 'value'}


def test_release20_seat_is_release19_on_the_c01vm_net():
    """``--release r20`` is the candidate of the confirmation #630 (experiments/c01vm-gs-confirm.json, the R19 fast v3
    seat on checkpoints/value-c01vm vs the same seat on t16v3) as the daemon serves Release 19: identical to Release 19
    in every daemon table except the value-net stem, and that stem differs only in its PINS_V3 entry. Opt-in: the
    default stays Release 14."""
    from scripts import value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    tables = (openhex_daemon.LADDER_SEATS, openhex_daemon.LADDER_VALUE_SWAP, openhex_daemon.LADDER_SWAP_BASE)
    diff = [i for i, table in enumerate(tables) if table['r20'] != table['r19']]
    assert diff == [1]   # only LADDER_VALUE_SWAP
    assert openhex_daemon.LADDER_VALUE_SWAP['r20'] == 'checkpoints/value-c01vm'
    assert 'checkpoints/value-c01vm' in vs.PINS_V3 and 'checkpoints/value-c01vm' not in vs.PINS
    assert vs.PINS_V3['checkpoints/value-c01vm'][:2] == ('c01vm', C01VM_NPZ)
    r19, r20 = openhex_daemon.value_net('r19'), openhex_daemon.value_net('r20')
    assert {k for k in r19.keys() | r20.keys() if r19.get(k) != r20.get(k)} == {'stem', 'value_arm', 'npz_sha256'}
    assert r20 == {**r19, 'stem': 'checkpoints/value-c01vm', 'value_arm': 'c01vm', 'npz_sha256': C01VM_NPZ}
    confirm = json.loads((ROOT / 'experiments' / 'c01vm-gs-confirm.json').read_text())
    assert confirm['candidate'] == 'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:checkpoints/value-c01vm'
    assert confirm['control'].split(' ')[0] == \
        'plugin:scripts.vpto_perf_v3:make_r16_vp_to_v3_fast_seat:checkpoints/value-t16v3'
    assert confirm['artifacts']['value_c01vm']['npz_sha256'] == C01VM_NPZ
    assert confirm['artifacts']['value_c01vm']['meta_sha256'] == vs.PINS_V3['checkpoints/value-c01vm'][2]


def test_release20_seat_is_unchanged_by_release21(monkeypatch):
    """Release 21 adds a seat; Release 20 keeps its exact tables, recorded value net and stock construction."""
    from scripts import r20_closer_dc as cd, value_swap_seat as vs
    assert openhex_daemon.LADDER_SEATS['r20'] == ('planner_hybrid_158k_d12', True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r20'] == 'checkpoints/value-c01vm'
    assert openhex_daemon.LADDER_SWAP_BASE['r20'] == 'planner_hybrid_158k_d12_ta_value_vh_to_vplace'
    assert 'r20' not in openhex_daemon.LADDER_CLOSER_ARM
    assert openhex_daemon.value_net('r20') == {
        'stem': 'checkpoints/value-c01vm', 'value_arm': 'c01vm', 'npz_sha256': C01VM_NPZ, 'encoder': 'v3',
        'trade_answers': 'value', 'trade_offers': 'value', 'placement': 'value'}
    monkeypatch.setattr(cd, 'make_closer_planner', lambda *a, **k: pytest.fail('r20 is not a closer seat'))
    monkeypatch.setattr(vs, 'make_planner', lambda stem, rng, base: (stem, base))
    assert openhex_daemon.seat_factory('r20')(3) == ('checkpoints/value-c01vm',
                                                     'planner_hybrid_158k_d12_ta_value_vh_to_vplace')


def test_release21_seat_is_release20_plus_the_screened_arm_c(monkeypatch):
    """``--release r21`` is arm C of the combo screen (#636, ``r20_closer_dc.make_r20_closer_dc_seat`` on c01vm):
    Release 20 in every value-swap table, plus the arm. Its factory builds the arena seat's planner at float64,
    whatever arena dtype is declared. Opt-in: the default stays Release 14."""
    from scripts import r20_closer_dc as cd
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    for table in (openhex_daemon.LADDER_SEATS, openhex_daemon.LADDER_VALUE_SWAP, openhex_daemon.LADDER_SWAP_BASE):
        assert table['r21'] == table['r20']
    assert openhex_daemon.LADDER_CLOSER_ARM['r21'] == cd.FACTORIES['make_r20_closer_dc_seat'] == 'C'
    assert set(cd.ARMS['C']) == set(cd.FLAGS) == {'closer', 'denial', 'belief', 'stop8', 'dc'}
    assert openhex_daemon.LADDER_VALUE_SWAP['r21'] == cd.STEM
    assert openhex_daemon.value_net('r21') == {**openhex_daemon.value_net('r20'),
                                               'closer_dc': 'r20-closer-dc-v1: closer+denial+belief+stop8+dc'}
    built = []
    monkeypatch.setattr(cd, 'make_closer_planner', lambda *a: built.append(a) or 'bot')
    assert openhex_daemon.seat_factory('r21')(11) == 'bot'
    (stem, rng, dtype, arm), = built
    assert (stem, dtype, arm) == ('checkpoints/value-c01vm', 'float64', 'C')
    import random
    assert rng.getstate() == random.Random(11).getstate()
    monkeypatch.setitem(openhex_daemon.LADDER_VALUE_SWAP, 'r21', 'checkpoints/value-t16v3')
    with pytest.raises(ValueError, match='re-declare'):
        openhex_daemon.seat_factory('r21')


def test_release21_seat_is_unchanged_by_release22():
    """Release 22 adds a seat; Release 21 keeps its exact tables and recorded value net."""
    assert openhex_daemon.LADDER_SEATS['r21'] == ('planner_hybrid_158k_d12', True)
    assert openhex_daemon.LADDER_VALUE_SWAP['r21'] == 'checkpoints/value-c01vm'
    assert openhex_daemon.LADDER_SWAP_BASE['r21'] == 'planner_hybrid_158k_d12_ta_value_vh_to_vplace'
    assert openhex_daemon.LADDER_CLOSER_ARM['r21'] == 'C'
    assert openhex_daemon.value_net('r21') == {
        'stem': 'checkpoints/value-c01vm', 'value_arm': 'c01vm', 'npz_sha256': C01VM_NPZ, 'encoder': 'v3',
        'trade_answers': 'value', 'trade_offers': 'value', 'placement': 'value',
        'closer_dc': 'r20-closer-dc-v1: closer+denial+belief+stop8+dc'}


def test_release22_seat_is_release21_on_the_c02v_net(monkeypatch):
    """``--release r22`` is the candidate of the confirmation #639 (experiments/c02v-gs-confirm.json); its control is
    Release 21. The two differ only in the value-net stem and its pin. The factory builds the arena seat's planner at
    float64. Opt-in: the default stays Release 14."""
    import random
    from scripts import r20_closer_dc as cd, value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14'
    for table in (openhex_daemon.LADDER_SEATS, openhex_daemon.LADDER_SWAP_BASE, openhex_daemon.LADDER_CLOSER_ARM):
        assert table['r22'] == table['r21']
    assert openhex_daemon.LADDER_VALUE_SWAP['r22'] == 'checkpoints/value-c02v'
    assert vs.PINS_V3['checkpoints/value-c02v'][:2] == ('c02v', C02V_NPZ)
    assert openhex_daemon.value_net('r22') == {**openhex_daemon.value_net('r21'), 'stem': 'checkpoints/value-c02v',
                                               'value_arm': 'c02v', 'npz_sha256': C02V_NPZ}
    confirm = json.loads((ROOT / 'experiments' / 'c02v-gs-confirm.json').read_text())
    seat = 'plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:'
    assert {m['name']: m['candidate'] for m in confirm['matchups']} == {
        'gs-c02v': seat + openhex_daemon.LADDER_VALUE_SWAP['r22'], 'gs-c01vm': seat + openhex_daemon.LADDER_VALUE_SWAP['r21']}
    assert confirm['artifacts']['value_c02v']['npz_sha256'] == C02V_NPZ
    assert confirm['artifacts']['value_c02v']['meta_sha256'] == vs.PINS_V3['checkpoints/value-c02v'][2]
    built = []
    monkeypatch.setattr(cd, 'make_closer_planner', lambda *a: built.append(a) or 'bot')
    assert openhex_daemon.seat_factory('r22')(11) == 'bot'
    (stem, rng, dtype, arm), = built
    assert (stem, dtype, arm) == ('checkpoints/value-c02v', 'float64', 'C')
    assert rng.getstate() == random.Random(11).getstate()


def test_release23_seat_is_release22_plus_the_turn_net(monkeypatch):
    """``--release r23`` is the arm ``gs-trades-robber`` of #663; its control is Release 22. Every table agrees with
    Release 22's but the arm, which adds the second net. Release 22 is unchanged, and the default stays Release 14."""
    import random
    from scripts import r20_closer_dc as cd, two_nets, value_swap_seat as vs
    assert openhex_daemon.LADDER_RELEASE == 'r14' and openhex_daemon.LADDER_CLOSER_ARM['r22'] == 'C'
    for table in (openhex_daemon.LADDER_SEATS, openhex_daemon.LADDER_SWAP_BASE, openhex_daemon.LADDER_VALUE_SWAP):
        assert table['r23'] == table['r22']
    assert openhex_daemon.LADDER_CLOSER_ARM['r23'] == cd.FACTORIES['make_r23_seat'] == 'R23' and cd.ARMS['R23'] == cd.ARMS['C']
    screen = json.loads((ROOT / 'experiments' / 'r23-two-nets-gs.json').read_text())['artifacts']
    plan, turn = two_nets.PAIR[two_nets.PLAN], two_nets.PAIR[two_nets.TURN]
    assert turn == tuple(screen['value_c02m'][k] for k in ('stem', 'npz_sha256', 'meta_sha256'))
    assert plan == tuple(screen['value_c02v'][k] for k in ('stem', 'npz_sha256', 'meta_sha256'))
    assert plan[1:] == vs.PINS_V3[plan[0]][1:3] and turn[0] not in vs.PINS_V3   # never usable as a plan net
    assert openhex_daemon.value_net('r23') == {**openhex_daemon.value_net('r22'), 'turn_net': {
        'stem': turn[0], 'npz_sha256': turn[1],
        'answers': ['offer a trade', 'answer an offer', 'move the robber after a 7']}}
    built = []
    monkeypatch.setattr(cd, 'make_closer_planner', lambda *a: built.append(a) or 'bot')
    assert openhex_daemon.seat_factory('r23')(11) == 'bot'
    (stem, rng, dtype, arm), = built
    assert (stem, dtype, arm) == ('checkpoints/value-c02v', 'float64', 'R23') and rng.getstate() == random.Random(11).getstate()


def test_release24_seat_is_release23_plus_the_screened_look_ahead(monkeypatch):
    """``--release r24`` is the arm ``gs-look`` of #670; its control is Release 23. Every table agrees with Release 23's, and
    look-ahead comes on top. Release 23 is unchanged, and the default stays Release 14."""
    import random
    from scripts import lookahead as la
    od = openhex_daemon
    assert od.LADDER_RELEASE == 'r14' and od.LADDER_LOOK == ('r24',)
    for table in (od.LADDER_SEATS, od.LADDER_SWAP_BASE, od.LADDER_VALUE_SWAP, od.LADDER_CLOSER_ARM):
        assert table['r24'] == table['r23']
    screen = json.loads((ROOT / 'experiments' / 'r23-lookahead-gs.json').read_text())
    look, note = screen['setting'], screen['look_ahead_artifacts']['fast network']
    assert (la.SIMS, la.WEIGHT) == (look['playouts'], look['weight']) and la.NET_SHA256 in note
    assert json.loads((ROOT / 'checkpoints' / 'fastroll-1m.meta.json').read_text())['sha256'] == la.NET_SHA256
    assert la.sources() == la.SOURCES_SHA256                # the committed library sources are the screened ones
    assert od.value_net('r24') == {**od.value_net('r23'), 'lookahead': {
        'playouts': 64, 'weight': .5, 'gap': .15, 'top': 5, 'horizon': 1,
        'playout_net_sha256': la.NET_SHA256, 'library_sources_sha256': la.SOURCES_SHA256}}
    built = []
    monkeypatch.setattr(la, 'make_release24_planner', lambda *a, live=False: built.append((*a, live)) or 'bot')
    assert od.seat_factory('r24')(11) == 'bot'
    (stem, rng, dtype, live), = built
    assert live and (stem, dtype) == ('checkpoints/value-c02v', 'float64') and rng.getstate() == random.Random(11).getstate()


def test_release24_refuses_an_incomplete_or_changed_set_before_anything_loads(tmp_path, monkeypatch):
    from scripts import lookahead as la, two_nets
    monkeypatch.setattr(two_nets, 'check_pair', lambda stem: None)          # its own tests: test_two_nets.py
    monkeypatch.setattr(la, 'make_look_planner', lambda *a, **k: type('Seat', (), {})())
    monkeypatch.setattr(la, 'library', lambda: None)
    net, lib = tmp_path / 'net.bin', tmp_path / 'lib.dylib'
    monkeypatch.setattr(la, 'NET', net)
    monkeypatch.setattr(la, 'LIBRARY', lib)
    build = lambda: openhex_daemon.seat_factory('r24')(3)  # noqa: E731
    with pytest.raises(FileNotFoundError):
        build()
    net.write_bytes(b'another network')
    with pytest.raises(ValueError, match='not the pinned playout network'):
        build()
    monkeypatch.setattr(la, 'NET_SHA256', la._sha(net))
    with pytest.raises(FileNotFoundError, match='build it with'):
        build()
    lib.write_bytes(b'library')
    note = lib.with_suffix('.json')
    for sources, binary in (('older sources', la._sha(lib)), (la.SOURCES_SHA256, 'another binary')):
        note.write_text(json.dumps({'sources': sources, 'binary': binary}))
        with pytest.raises(ValueError, match='was not built from these sources'):
            build()
    note.write_text(json.dumps({'sources': la.SOURCES_SHA256, 'binary': la._sha(lib)}))
    assert build().look_live
    assert not la.make_release24_planner('checkpoints/value-c02v', None).look_live      # only the daemon plays on after a failed playout
    monkeypatch.setattr(la, 'sources', lambda: 'changed since the screen')
    with pytest.raises(ValueError, match='not the playout sources'):
        build()


@pytest.mark.parametrize('release', ['r20', 'r21', 'r22'])
def test_c01vm_and_c02v_releases_fail_closed_on_other_bytes(tmp_path, monkeypatch, release):
    """The Release 20, 21 and 22 factories verify their npz and meta against PINS_V3 before anything loads: a missing file,
    one flipped npz byte or a meta naming another sha all refuse to build the seat."""
    from scripts import value_swap_seat as vs
    stem = openhex_daemon.LADDER_VALUE_SWAP[release]
    meta = (ROOT / f'{stem}.meta.json').read_bytes()
    (tmp_path / 'checkpoints').mkdir()
    monkeypatch.setattr(vs, 'ROOT', tmp_path)
    loaded = []
    monkeypatch.setattr(vs, 'load_net_v3', lambda s: loaded.append(s))
    monkeypatch.setattr(vs, '_base', lambda base, rng: loaded.append(base))
    factory = openhex_daemon.seat_factory(release)
    with pytest.raises(FileNotFoundError):
        factory(3)
    (tmp_path / f'{stem}.meta.json').write_bytes(meta)
    (tmp_path / f'{stem}.npz').write_bytes(b'not the pinned export')
    with pytest.raises(ValueError, match='hash mismatch'):
        factory(3)
    other = json.loads(meta)
    other['npz_sha256'] = T16V3_NPZ
    (tmp_path / f'{stem}.meta.json').write_text(json.dumps(other))
    with pytest.raises(ValueError, match='hash mismatch'):
        factory(3)
    assert loaded == []


def test_value_swap_factories_build_on_their_screened_bases(monkeypatch):
    from scripts import value_swap_seat as vs
    built = []
    monkeypatch.setattr(vs, 'make_planner', lambda stem, rng, dtype=None, base=None: built.append((stem, base)) or rng)
    for release, base in (('r15', vs.R14_BASE), ('r16', 'planner_hybrid_158k_d12_ta_value'),
                          ('r16vp', 'planner_hybrid_158k_d12_ta_value_vplace'),
                          ('r18', 'planner_hybrid_158k_d12_ta_value_vh_to_vplace')):
        openhex_daemon.seat_factory(release)(11)
        assert built[-1] == ('checkpoints/value-t15c', base)
    openhex_daemon.seat_factory('r19')(11)
    assert built[-1] == ('checkpoints/value-t16v3', 'planner_hybrid_158k_d12_ta_value_vh_to_vplace')
    openhex_daemon.seat_factory('r20')(11)
    assert built[-1] == ('checkpoints/value-c01vm', 'planner_hybrid_158k_d12_ta_value_vh_to_vplace')


@pytest.mark.parametrize('release, policy, counting, count_flag, want', [
    (None, None, False, False, ('r14', 'planner_hybrid_158k_d12', True)),
    ('r14', None, False, False, ('r14', 'planner_hybrid_158k_d12', True)),
    ('r15', None, False, False, ('r15', 'planner_hybrid_158k_d12', True)),
    ('r16', None, False, False, ('r16', 'planner_hybrid_158k_d12', True)),
    ('r16vp', None, False, False, ('r16vp', 'planner_hybrid_158k_d12', True)),
    ('r18', None, False, False, ('r18', 'planner_hybrid_158k_d12', True)),
    ('r19', None, False, False, ('r19', 'planner_hybrid_158k_d12', True)),
    ('r20', None, False, False, ('r20', 'planner_hybrid_158k_d12', True)),
    ('r21', None, False, False, ('r21', 'planner_hybrid_158k_d12', True)),
    ('r22', None, False, False, ('r22', 'planner_hybrid_158k_d12', True)),
    ('r23', None, False, False, ('r23', 'planner_hybrid_158k_d12', True)),
    ('r24', None, False, False, ('r24', 'planner_hybrid_158k_d12', True)),
    ('r13', None, False, False, ('r13', 'planner_hybrid_158k', False)),
    ('t9', None, False, False, ('t9', POLICY, False)),
    (None, 'planner_hybrid_158k', False, False, (None, 'planner_hybrid_158k', False)),
    (None, 'planner_hybrid_158k', True, True, (None, 'planner_hybrid_158k', True)),
])
def test_resolve_seat(release, policy, counting, count_flag, want):
    assert openhex_daemon.resolve_seat(release, policy, count_flag) == want


class _Stop(Exception):
    pass


def _launch(monkeypatch, argv):
    """Run ``main`` up to the ladder loop; return the bridge it built and run()'s keyword arguments."""
    seen = {}
    monkeypatch.setattr(openhex_daemon, 'LadderClient', lambda key, base: object())
    monkeypatch.setattr(openhex_daemon, 'warm', lambda bridge: {'policy': bridge.policy_name})

    def run(client, bridge, **kw):
        seen.update(bridge=bridge, **kw)
        raise _Stop
    monkeypatch.setattr(openhex_daemon, 'run', run)
    with pytest.raises(_Stop):
        openhex_daemon.main(['--api-key', 'K', *argv])
    return seen


def test_default_launch_is_the_non_strict_counted_release14_seat(monkeypatch):
    seen = _launch(monkeypatch, ['--mode', '4p', '--games', '1'])
    bridge = seen['bridge']
    assert isinstance(bridge, dc.CountedBridge) and bridge.strict is False
    assert bridge.policy_name == 'planner_hybrid_158k_d12' and seen['release'] == 'r14'
    assert bridge.factory is None


@pytest.mark.parametrize('release', ['r15', 'r16', 'r16vp', 'r18', 'r19', 'r20', 'r21', 'r22', 'r23', 'r24'])
def test_value_swap_launch_is_the_non_strict_counted_seat_with_the_swap_factory(monkeypatch, release):
    seen = _launch(monkeypatch, ['--release', release, '--mode', '4p', '--games', '1'])
    bridge = seen['bridge']
    assert isinstance(bridge, dc.CountedBridge) and bridge.strict is False
    assert bridge.policy_name == 'planner_hybrid_158k_d12' and seen['release'] == release
    assert bridge.factory is not None


@pytest.mark.parametrize('release, policy', [('r13', 'planner_hybrid_158k'), ('t9', POLICY)])
def test_rollback_seats_use_the_snapshot_bridge(monkeypatch, release, policy):
    seen = _launch(monkeypatch, ['--release', release])
    bridge = seen['bridge']
    assert type(bridge) is Bridge and bridge.policy_name == policy and seen['release'] == release
    assert bridge.factory is None


def test_release14_stays_a_rollback_seat(monkeypatch):
    seen = _launch(monkeypatch, ['--release', 'r14'])
    bridge = seen['bridge']
    assert isinstance(bridge, dc.CountedBridge) and bridge.strict is False and bridge.factory is None
    assert bridge.policy_name == 'planner_hybrid_158k_d12' and seen['release'] == 'r14'


def test_count_cards_only_with_policy(monkeypatch):
    with pytest.raises(SystemExit) as exit_info:
        openhex_daemon.main(['--api-key', 'K', '--release', 'r13', '--count-cards'])
    assert exit_info.value.code == 2
    with pytest.raises(SystemExit):
        openhex_daemon.main(['--api-key', 'K', '--release', 'r13', '--policy', 'planner_hybrid_158k'])
    seen = _launch(monkeypatch, ['--policy', 'planner_hybrid_158k', '--count-cards'])
    assert isinstance(seen['bridge'], dc.CountedBridge) and seen['bridge'].strict is False
    assert seen['release'] is None


@pytest.mark.parametrize('exc', [RuntimeError('GET events: HTTP 503 {"secret": "payload"}'), OSError('reset')])
def test_ladder_counting_falls_back_with_a_sanitized_reason(exc):
    """The live seat is non-strict: a failed event-stream read plays the pinned snapshot and the reply names only
    the exception class (the arena's held-out seat was strict and never fell back)."""
    class Inner:
        def __init__(self):
            self.seen = []

        def choose(self, view, seat):
            self.seen.append(view)
            return 'ok'

    class Snapshot:
        events = ({'action': {'type': 'openhex_hands'}},)

    def read():
        raise exc
    inner, view = Inner(), Snapshot()
    policy = dc.CountedPolicy(inner, read, strict=False)
    assert policy.choose(view, 0) == 'ok' and inner.seen == [view]
    assert policy.last == {'identity': dc.IDENTITY, 'fallback': type(exc).__name__}
    assert 'payload' not in json.dumps(policy.last)


@pytest.mark.parametrize('release', ['r14', 'r15', 'r16', 'r16vp', 'r18', 'r19', 'r20', 'r21', 'r22', 'r23', 'r24'])
def test_release_is_recorded_per_game(tmp_path, monkeypatch, release):
    """Each ladder game's meta.json names the release and the counting identity (verification reads these)."""
    class Client:
        def __init__(self):
            self.calls = 0

        def active_games(self):
            return [{'id': 'g1'}]

        def get_state(self, game_id):
            return {'game': {'winner': None}}

        def leave_queue(self, mode):
            pass

    class Driver:
        def __init__(self, *a, **k):
            self.stats = {}

        def run(self):
            return {'end_reason': 'completed', 'timeouts': 0, 'rejected': 0, 'fallbacks': 0, 'decisions': 0,
                    'think_ms': [], 'server_refused': 0, 'ambiguous_writes': 0, 'removed': False,
                    'log_verified': True}

    bridge = dc.CountedBridge(dc.R14_POLICY, events_for=lambda game_id: None, strict=False)
    monkeypatch.setattr(openhex_daemon, 'SeatDriver', Driver)
    openhex_daemon.run(Client(), bridge, games=1, records=tmp_path, log=lambda *_: None, release=release)
    meta = json.loads((tmp_path / 'g1' / 'meta.json').read_text())
    assert meta['release'] == release and meta['policy'] == 'planner_hybrid_158k_d12'
    assert meta['card_counting'] == dc.IDENTITY
    if release in ('r15', 'r16', 'r16vp', 'r18', 'r19', 'r20', 'r21', 'r22', 'r23', 'r24'):
        assert meta['value_net'] == openhex_daemon.value_net(release)
        assert meta['value_net']['value_arm'] == {'r19': 't16v3', 'r20': 'c01vm', 'r21': 'c01vm',
                                                    'r22': 'c02v', 'r23': 'c02v', 'r24': 'c02v'}.get(release, 't15c')
        assert meta['value_net'].get('encoder') == ('v3' if release in ('r19', 'r20', 'r21', 'r22', 'r23', 'r24') else None)
        assert meta['value_net'].get('trade_answers') == (None if release == 'r15' else 'value')
        assert meta['value_net'].get('placement') == ('value' if release in ('r16vp', 'r18', 'r19', 'r20', 'r21', 'r22', 'r23', 'r24')
                                                         else None)
        assert meta['value_net'].get('trade_offers') == ('value' if release in ('r18', 'r19', 'r20', 'r21', 'r22', 'r23', 'r24') else None)
        assert ('closer_dc' in meta['value_net']) == (release in ('r21', 'r22', 'r23', 'r24'))
        assert ('turn_net' in meta['value_net']) == (release in ('r23', 'r24'))
        assert ('lookahead' in meta['value_net']) == (release == 'r24')
    else:
        assert 'value_net' not in meta


@pytest.mark.parametrize('release', ['r14', 'r13'])
def test_release_seat_policies_construct_with_local_weights(release):
    """With the local Release 13 export present, the Release 14 and Release 13 seat policies build (float64,
    the production precision: no arena dtype binding)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai import arena_tiles, bots, hybrid_serving as hs
    if not (hs.CHECKPOINTS / 'u158.npz').exists():
        pytest.skip('needs local Release 13 weights')
    assert arena_tiles.bound_dtype({}) is None
    policy, _ = openhex_daemon.LADDER_SEATS[release]
    try:
        bot = bots.make_policy(policy, 0)
    except ValueError as exc:
        pytest.skip(f'{policy} unavailable locally: {exc}')
    assert bot.joint_sha256 == hs.RELEASES[hs.PRIMARY][1]


def test_t9_rollback_seat_constructs_with_local_weights():
    pytest.importorskip('numpy')
    from catan_ai import bots
    if not (ROOT / 'checkpoints' / 'value_tiles_va_t9.npz').exists():
        pytest.skip('needs local T9 weights')
    try:
        bot = bots.make_policy(openhex_daemon.LADDER_SEATS['t9'][0], 0)
    except ValueError as exc:
        pytest.skip(f'{POLICY} unavailable locally: {exc}')
    assert hasattr(bot, 'choose')


def test_release15_seat_constructs_with_local_weights():
    """With the local Release 13 export and the t15c export present, the ``--release r15`` per-game factory builds the
    Release 14 planner with only its value net replaced by t15c, in float64 (no arena dtype binding)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai import arena_tiles, bots, hybrid_serving as hs
    from scripts import value_swap_seat as vs
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    assert arena_tiles.bound_dtype({}) is None
    r15 = openhex_daemon.seat_factory('r15')(7)
    r14 = bots.make_policy(dc.R14_POLICY, 7)
    assert type(r15).__name__ == type(r14).__name__ and r15.cfg == r14.cfg
    assert r15.joint_sha256 == r14.joint_sha256 == hs.RELEASES[hs.PRIMARY][1]
    assert r15.setup_net.meta['npz_sha256'] == r14.setup_net.meta['npz_sha256']
    assert r15.net.meta['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1] != r14.net.meta['npz_sha256']
    assert r15.VALUE_ARM == 't15c'


def test_release16_seat_constructs_and_is_release15_without_offers():
    """With local weights, the ``--release r16`` factory builds the Release 15 planner with ``TradeAnswerMixin``
    (arm 'value', on) in front and nothing else changed. In native self-play it chooses Release 15's action at every
    decision with no answerable trade offer pending; at the offers it may differ (the game follows Release 15)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import trade_answers_r15 as ta, value_swap_seat as vs
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    r16 = openhex_daemon.seat_factory('r16')(7)
    r15 = openhex_daemon.seat_factory('r15')(7)
    assert type(r16).__name__ == 'TradeAnswer_value_' + type(r15).__name__ and type(r16).__mro__[1] is ta.TradeAnswerMixin
    assert type(r16).__mro__[3:] == type(r15).__mro__[1:]
    assert r16.TA == 'value' and r16.cfg == r15.cfg and r16.joint_sha256 == r15.joint_sha256
    assert r16.net.meta['npz_sha256'] == r15.net.meta['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]
    assert r16.rng.getstate() == r15.rng.getstate()
    assert r16.admission_identity()['trade_answers'].startswith('value')
    seed = 173   # Release 15 self-play on this seed meets answerable offers (tests/test_r15_ta_seat.py)
    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [openhex_daemon.seat_factory('r15')(seed * 17 + i + 1) for i in range(4)]
    twins = [openhex_daemon.seat_factory('r16')(seed * 17 + i + 1) for i in range(4)]
    plain = offers = 0
    while game.winner is None and game.turn < 1000:
        s = game.current
        view = Observation.for_policy(game, s, bots[s])
        want = bots[s].choose(view, s)
        got = twins[s].choose(Observation.for_policy(game, s, twins[s]), s)
        if ta.answer_options(view) is None:
            assert got == want
            plain += 1
        else:
            offers += 1
        game.apply(s, want)
    assert game.winner is not None and plain > 100 and offers > 0


def test_r16vp_seat_constructs_and_is_release16_after_setup():
    """With local weights, the ``--release r16vp`` factory builds the Release 16 planner with ``ValuePlacementMixin`` in
    front and nothing else changed. In one full native self-play game, four Release 16 seats given the same setup
    actions then choose every later action exactly as the four R16-VP seats did."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import value_placement as vp, value_swap_seat as vs
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    r16vp = openhex_daemon.seat_factory('r16vp')(7)
    r16 = openhex_daemon.seat_factory('r16')(7)
    assert type(r16vp).__mro__[1] is vp.ValuePlacementMixin and r16vp.VPLACE and r16vp.TA == 'value'
    assert [c.__name__ for c in type(r16vp).__mro__[2:]] == [c.__name__ for c in type(r16).__mro__]
    assert r16vp.cfg == r16.cfg and r16vp.joint_sha256 == r16.joint_sha256 and r16vp.rng.getstate() == r16.rng.getstate()
    assert r16vp.net.meta['npz_sha256'] == r16.net.meta['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]
    assert r16vp.setup_net.meta['npz_sha256'] == r16.setup_net.meta['npz_sha256']
    assert r16vp.admission_identity()['placement'].startswith('value lookahead: K=8 N=6')
    seed = 173

    def play(release, forced=None):
        game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
        bots = [openhex_daemon.seat_factory(release)(seed * 17 + i + 1) for i in range(4)]
        trace = []
        while game.winner is None and game.turn < 1000:
            p = game.current
            if forced is not None and game.phase in vp.SETUP:
                action = forced[len(trace)][1]
            else:
                action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            game.apply(p, action)
        return trace, (game.winner, game.turn), bots

    got, end, bots = play('r16vp')
    assert end[0] is not None
    assert sum(b.vplace_stats['settlement_flips'] + b.vplace_stats['road_flips'] for b in bots) > 0
    want, want_end, _ = play('r16', forced=got)
    assert want == got and want_end == end


def test_release18_seat_constructs_and_is_the_screened_stack():
    """With local weights, the ``--release r18`` factory builds the Release 16 planner with ``ValueHeuristicMixin`` (arm
    'to') and then ``ValuePlacementMixin`` in front, and nothing else changed: same config, joint export, RNG state, t15c
    and setup nets as R16-VP. In one full native self-play game (which makes value-net offers), four R16 + TO seats
    (``make_r16_vh_to_seat``'s base) given the same setup actions then choose every later action exactly as the four
    Release 18 seats did: only setup is R16-VP's."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    import random
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import value_heuristics_r16 as vh, value_placement as vp, value_swap_seat as vs
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    r18 = openhex_daemon.seat_factory('r18')(7)
    r16vp = openhex_daemon.seat_factory('r16vp')(7)
    mro = type(r18).__mro__
    # [vplace class, ValuePlacementMixin, TO class, ValueHeuristicMixin, then R16-VP's Release 16 planner classes]
    assert mro[1] is vp.ValuePlacementMixin and mro[3] is vh.ValueHeuristicMixin
    assert r18.VPLACE and r18.VH == 'to' and r18.TA == 'value'
    assert [c.__name__ for c in mro[4:]] == [c.__name__ for c in type(r16vp).__mro__[2:]]
    assert r18.cfg == r16vp.cfg and r18.joint_sha256 == r16vp.joint_sha256 and r18.rng.getstate() == r16vp.rng.getstate()
    assert r18.net.meta['npz_sha256'] == r16vp.net.meta['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]
    assert r18.setup_net.meta['npz_sha256'] == r16vp.setup_net.meta['npz_sha256']
    ident = r18.admission_identity()
    assert ident['placement'].startswith('value lookahead: K=8 N=6') and ident['value_heuristics'].startswith('to:')
    seed = 173

    def play(make, forced=None):
        game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
        bots = [make(seed * 17 + i + 1) for i in range(4)]
        trace = []
        while game.winner is None and game.turn < 1000:
            p = game.current
            if forced is not None and game.phase in vp.SETUP:
                action = forced[len(trace)][1]
            else:
                action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            game.apply(p, action)
        return trace, (game.winner, game.turn), bots

    to_base = vs.FACTORY_BASES['make_r16_vh_to_seat']
    got, end, bots = play(openhex_daemon.seat_factory('r18'))
    assert end[0] is not None
    assert sum(b.vh_stats['offer_calls'] for b in bots) > 0
    want, want_end, _ = play(lambda s: vs.make_planner('checkpoints/value-t15c', random.Random(s), base=to_base),
                             forced=got)
    assert want == got and want_end == end


def test_release19_seat_constructs_and_is_the_heldout_candidate():
    """With local weights, the ``--release r19`` factory builds the Release 18 planner (same classes, config, joint
    export, RNG state and P1 setup net) with only ``net`` replaced: the t16v3 encoder-v3 net, served on v3 rows
    (``tiles_value_v3.V3ServingNet``) and float64 NumPy as every ladder seat. In one full native self-play game (which
    makes value-net offers), four seats built as the held-out candidate builds its per-game policies
    (``make_planner(t16v3, base=FACTORY_BASES['make_r16_vp_to_v3_seat'])``) choose every action exactly as the four
    Release 19 seats did, and four Release 18 seats on the same seed do not (the swap changes play)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    import random
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import value_swap_seat as vs
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c', 'value-t16v3'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    r19 = openhex_daemon.seat_factory('r19')(7)
    r18 = openhex_daemon.seat_factory('r18')(7)
    assert [c.__name__ for c in type(r19).__mro__] == [c.__name__ for c in type(r18).__mro__]
    assert r19.VPLACE and r19.VH == 'to' and r19.TA == 'value' and r19.VALUE_ARM == 't16v3'
    assert r19.cfg == r18.cfg and r19.joint_sha256 == r18.joint_sha256 and r19.rng.getstate() == r18.rng.getstate()
    assert r19.setup_net.meta['npz_sha256'] == r18.setup_net.meta['npz_sha256']
    assert type(r19.net).__name__ == 'V3ServingNet' and r19.net.dtype_name == 'float64'
    assert r19.net.meta['npz_sha256'] == vs.PINS_V3['checkpoints/value-t16v3'][1]
    assert r18.net.meta['npz_sha256'] == vs.PINS['checkpoints/value-t15c'][1]
    seed = 173

    def play(make):
        game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
        bots = [make(seed * 17 + i + 1) for i in range(4)]
        trace = []
        while game.winner is None and game.turn < 1000:
            p = game.current
            action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            game.apply(p, action)
        return trace, (game.winner, game.turn), bots

    got, end, bots = play(openhex_daemon.seat_factory('r19'))
    assert end[0] is not None
    assert sum(b.vh_stats['offer_calls'] for b in bots) > 0
    base = vs.FACTORY_BASES['make_r16_vp_to_v3_seat']
    want, want_end, _ = play(lambda s: vs.make_planner('checkpoints/value-t16v3', random.Random(s), base=base))
    assert want == got and want_end == end
    other, _, _ = play(openhex_daemon.seat_factory('r18'))
    assert other != got


def test_release20_seat_constructs_and_is_the_confirmed_candidate():
    """With local weights, the ``--release r20`` factory builds the Release 19 planner (same classes, config, joint
    export, RNG state and P1 setup net) with only ``net`` replaced by c01vm (pinned npz, v3 rows, float64 NumPy). In one
    full native self-play game, four Release 20 seats choose every action exactly as four seats of the confirmation's
    candidate construction (``vpto_perf_v3.make_fast_planner`` on c01vm, the #517 fast path, here at float64) and as
    ``make_planner(c01vm, base=FACTORY_BASES['make_r16_vp_to_v3_seat'])``, and four Release 19 seats on the same seed
    do not (the swap changes play)."""
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    import random
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import value_swap_seat as vs
    from scripts import vpto_perf_v3
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t16v3', 'value-c01vm'):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')
    r20 = openhex_daemon.seat_factory('r20')(7)
    r19 = openhex_daemon.seat_factory('r19')(7)
    assert [c.__name__ for c in type(r20).__mro__] == [c.__name__ for c in type(r19).__mro__]
    assert r20.VPLACE and r20.VH == 'to' and r20.TA == 'value' and r20.VALUE_ARM == 'c01vm' and r19.VALUE_ARM == 't16v3'
    assert r20.cfg == r19.cfg and r20.joint_sha256 == r19.joint_sha256 and r20.rng.getstate() == r19.rng.getstate()
    assert r20.setup_net.meta['npz_sha256'] == r19.setup_net.meta['npz_sha256']
    assert type(r20.net).__name__ == 'V3ServingNet' and r20.net.dtype_name == 'float64'
    assert r20.net.meta['npz_sha256'] == vs.PINS_V3['checkpoints/value-c01vm'][1] == C01VM_NPZ
    assert r19.net.meta['npz_sha256'] == vs.PINS_V3['checkpoints/value-t16v3'][1] == T16V3_NPZ
    seed = 173

    def play(make):
        game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
        bots = [make(seed * 17 + i + 1) for i in range(4)]
        trace = []
        while game.winner is None and game.turn < 1000:
            p = game.current
            action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            trace.append((p, action))
            game.apply(p, action)
        return trace, (game.winner, game.turn), bots

    got, end, bots = play(openhex_daemon.seat_factory('r20'))
    assert end[0] is not None
    assert sum(b.vh_stats['offer_calls'] for b in bots) > 0
    base = vs.FACTORY_BASES['make_r16_vp_to_v3_seat']
    want, want_end, _ = play(lambda s: vs.make_planner('checkpoints/value-c01vm', random.Random(s), base=base))
    assert want == got and want_end == end
    fast, fast_end, _ = play(lambda s: vpto_perf_v3.make_fast_planner('checkpoints/value-c01vm', random.Random(s),
                                                                      'float64'))
    assert fast == got and fast_end == end
    other, _, _ = play(openhex_daemon.seat_factory('r19'))
    assert other != got


def _closer_weights(*stems):
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-c01vm', *stems):
        if not (ROOT / 'checkpoints' / f'{name}.npz').exists():
            pytest.skip(f'needs local {name}.npz')


def test_release21_seat_constructs_and_is_arm_c():
    """With local weights, the ``--release r21`` factory builds the arm C planner in front of Release 20's: same
    config, joint export, RNG state, P1 setup net and c01vm bytes, float64, and the arm's own admission identity. Four
    of them replay ``r20_closer_dc.play(arm='C')`` move for move on one seed, and four Release 20 seats do not."""
    _closer_weights()
    import hashlib
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import r20_closer_dc as cd
    r21, r20 = (openhex_daemon.seat_factory(r)(7) for r in ('r21', 'r20'))
    assert isinstance(r21, cd.CloserDCMixin) and r21.CD_FLAGS == frozenset(cd.ARMS['C'])
    assert not isinstance(r20, cd.CloserDCMixin)
    assert r21.VPLACE and r21.VH == 'to' and r21.TA == 'value' and r21.VALUE_ARM == 'c01vm'
    assert r21.cfg == r20.cfg and r21.joint_sha256 == r20.joint_sha256 and r21.rng.getstate() == r20.rng.getstate()
    assert r21.setup_net.meta['npz_sha256'] == r20.setup_net.meta['npz_sha256']
    assert r21.net.meta['npz_sha256'] == r20.net.meta['npz_sha256'] == C01VM_NPZ
    assert r21.net.dtype_name == 'float64' and type(r21.net).__name__ == 'BeliefServingNet'
    assert r21.admission_identity()['closer_dc'] == openhex_daemon.value_net('r21')['closer_dc']
    seed = 23899990   # arm C meets winnable turns here (tests/test_r20_closer_dc.py)

    def digest(release):
        game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
        bots = [openhex_daemon.seat_factory(release)(seed * 17 + i + 1) for i in range(4)]
        out = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            p = game.current
            action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
            out.update(json.dumps([p, action], sort_keys=True).encode())
            game.apply(p, action)
        out.update(json.dumps([game.winner, game.turn]).encode())
        return out.hexdigest()

    want, _ = cd.play(cd.STEM, seed, 'float64', 'C')
    assert digest('r21') == want
    assert digest('r20') == cd.play(cd.STEM, seed, 'float64', 'off')[0] != want


def test_release22_seat_constructs_and_is_release21_on_c02v():
    """With local weights, the ``--release r22`` factory builds Release 21's planner with only ``net`` replaced by c02v
    (float64). Four of them replay ``r20_closer_dc.play`` on c02v move for move on one seed; Release 21's game differs."""
    _closer_weights('value-c02v')
    import hashlib
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from scripts import r20_closer_dc as cd
    r22, r21 = (openhex_daemon.seat_factory(r)(7) for r in ('r22', 'r21'))
    assert [c.__name__ for c in type(r22).__mro__] == [c.__name__ for c in type(r21).__mro__]
    assert r22.CD_FLAGS == r21.CD_FLAGS == frozenset(cd.ARMS['C'])
    assert r22.cfg == r21.cfg and r22.joint_sha256 == r21.joint_sha256 and r22.rng.getstate() == r21.rng.getstate()
    assert r22.setup_net.meta['npz_sha256'] == r21.setup_net.meta['npz_sha256']
    assert (r22.VALUE_ARM, r22.net.meta['npz_sha256']) == ('c02v', C02V_NPZ)
    assert (r21.VALUE_ARM, r21.net.meta['npz_sha256']) == ('c01vm', C01VM_NPZ)
    assert r22.net.dtype_name == 'float64' and type(r22.net).__name__ == 'BeliefServingNet'
    assert r22.admission_identity()['closer_dc'] == openhex_daemon.value_net('r22')['closer_dc']
    seed = 23899990

    game = Game.new([f'value-swap-{i}' for i in range(4)], seed)
    bots = [openhex_daemon.seat_factory('r22')(seed * 17 + i + 1) for i in range(4)]
    out = hashlib.sha256()
    while game.winner is None and game.turn < 1000:
        p = game.current
        action = bots[p].choose(Observation.for_policy(game, p, bots[p]), p)
        out.update(json.dumps([p, action], sort_keys=True).encode())
        game.apply(p, action)
    out.update(json.dumps([game.winner, game.turn]).encode())
    assert out.hexdigest() == cd.play('checkpoints/value-c02v', seed, 'float64', 'C')[0]
    assert out.hexdigest() != cd.play(cd.STEM, seed, 'float64', 'C')[0]


@pytest.mark.parametrize('release', ['r21', 'r22', 'r23', 'r24'])
def test_closer_release_bridge_submits_the_arm_c_arena_seats_actions(monkeypatch, release):
    """The daemon's own bridge (non-strict ``CountedBridge`` on the release's factory) at a local OpenHex table submits every
    action the screened arena seat submits, partner gates included, with no counting
    fallback. The arena seat runs its declared float32 when this process binds it
    (``CATAN_ARENA_TILES_DTYPE`` and the Accelerate kernels), else float64."""
    _closer_weights(openhex_daemon.LADDER_VALUE_SWAP[release].split('/')[1], *(['value-c02m'] if release in ('r23', 'r24') else []))
    from catan_ai.arena_tiles import bound_dtype
    from scripts import r20_closer_dc as cd
    from tools.openhex import arena
    from tools.openhex.client import REFERENCE, LocalTable, SeatDriver
    if not (REFERENCE / 'openhex/engine.py').exists():
        pytest.skip('needs local OpenHex')
    seat = {'r23': 'r20_closer_dc:make_r23_seat', 'r24': 'lookahead:make_r23_look_seat'}.get(release, 'r20_closer_dc:make_r20_closer_dc_seat')
    spec = f'plugin:scripts.{seat}:{openhex_daemon.LADDER_VALUE_SWAP[release]}'
    if release == 'r24':
        from scripts import lookahead as la
        if not (la.NET.exists() and la.LIBRARY.exists()):
            pytest.skip('needs the playout network and the built library')
    make = cd.make_closer_planner
    if bound_dtype() is None:
        monkeypatch.setattr(cd, 'make_closer_planner', lambda stem, rng, dtype=None, arm='off': make(stem, rng, 'float64', arm))
    submit = LocalTable.submit

    def play():
        log = []

        def recording(self, color, action):
            log.append((color, action))
            return submit(self, color, action)
        with monkeypatch.context() as m:
            m.setattr(LocalTable, 'submit', recording)
            row, _ = arena.play_game(172, 0, [spec] * 4, max_actions=5000)
        assert row['healthy'] and row['crash'] is None and row['reply_fallbacks'] == [0] * 4
        return log, row

    want, want_row = play()
    bridges = []

    def daemon_seat(spec, table, color, seed, game_id):
        client = table.client(color)
        bridge = dc.CountedBridge('planner_hybrid_158k_d12', seed=seed, factory=openhex_daemon.seat_factory(release),
                                  events_for=dc.local_events(client), strict=False)
        bridges.append(bridge)
        return SeatDriver(client, bridge, f'counted-{color}-{seed}')
    monkeypatch.setattr(arena, 'make_seat', daemon_seat)
    got, got_row = play()
    assert len(bridges) == 4 and all(b.counting_fallbacks == 0 for b in bridges)
    assert got == want and got_row['vp'] == want_row['vp'] and got_row['turns'] == want_row['turns']
    arms = [d['closer_dc'] for seat in want_row['diagnostics'] for d in seat if d.get('decision') == 'closer_dc']
    assert len(arms) == 4 and sum(a['dc_decisions'] + a['closer_acts'] + a['denial_offer_calls'] for a in arms) > 0
