"""The look-ahead screens: their arms, size and routing. Needs no weights and no library."""
import json
from pathlib import Path

import pytest

pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
from scripts import lookahead as la

CONFIGS = [(json.loads((ROOT / 'experiments' / f'{r}-lookahead-gs.json').read_text()), r, arm, control)
           for r, arm, control in (('r22', 'C', 'make_r20_closer_dc_seat'), ('r23', 'R23', 'make_r23_seat'))]
each = pytest.mark.parametrize('cfg,release,arm,factory', CONFIGS, ids=['r22', 'r23'])


@each
def test_size_and_seeds(cfg, release, arm, factory):
    from tools.openhex.arena import check_power
    assert check_power(cfg)['joint'] >= .8
    first, n = cfg['seeds']
    assert cfg['tiles_qualification']['seed'] == first + 4 * n


@each
def test_declared_setting_is_the_seats(cfg, release, arm, factory):
    s = cfg['setting']
    assert (s['playouts'], s['weight']) == (la.SIMS, la.WEIGHT)
    assert f'up to {la.TOP}' in s['plans'] and f'{la.GAP} log-odds' in s['plans']
    assert la.NET_SHA256 in cfg['look_ahead_artifacts']['fast network']


