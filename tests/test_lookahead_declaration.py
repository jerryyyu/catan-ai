"""The look-ahead screen: its arms, size and routing. Needs no weights and no library."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from scripts import lookahead as la  # noqa: E402
from scripts import openhex_arena as oa  # noqa: E402

CFG = json.loads((ROOT / 'experiments' / 'r22-lookahead-gs.json').read_text())


def test_two_arms_differ_only_in_look_ahead():
    control, look = CFG['matchups']
    assert control['candidate'].endswith('make_r20_closer_dc_seat:' + la.STEM)
    assert look['candidate'] == oa.LOOK_MODULE + oa.LOOK_FACTORY + ':' + la.STEM
    assert control['opponents'] == look['opponents'] == ['plugin:tools.openhex.goodsettler_accel:make:uniform'] * 3
    gate, = CFG['gates']
    assert (gate['candidate'], gate['control'], gate['min_lcb']) == ('gs-look', 'gs-r22', 0.0)


def test_size_and_seeds():
    from tools.openhex.arena import check_power
    assert check_power(CFG)['joint'] >= .8
    first, n = CFG['seeds']
    assert CFG['tiles_qualification']['seed'] == first + 4 * n


def test_declared_setting_is_the_seats():
    s = CFG['setting']
    assert (s['playouts'], s['weight']) == (la.SIMS, la.WEIGHT)
    assert f'up to {la.TOP}' in s['plans'] and f'{la.GAP} log-odds' in s['plans']
    assert la.NET_SHA256 in CFG['look_ahead_artifacts']['fast network']


def test_only_c02v_and_the_known_factory_are_admitted():
    spec = CFG['matchups'][1]['candidate']
    assert oa._look(spec) and oa._swap_seat(spec)[0] == la.STEM
    for bad in (spec.replace('value-c02v', 'value-c01vm'), spec.replace(oa.LOOK_FACTORY, 'make_other_seat')):
        with pytest.raises(oa.AdmissionRefused):
            oa._swap_seat(bad)
