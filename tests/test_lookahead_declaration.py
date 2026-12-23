"""The look-ahead screens: their arms, size and routing. Needs no weights and no library."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('numpy')
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from scripts import lookahead as la  # noqa: E402
from scripts import openhex_arena as oa  # noqa: E402

CONFIGS = [(json.loads((ROOT / 'experiments' / f'{r}-lookahead-gs.json').read_text()), r, arm, control)
           for r, arm, control in (('r22', 'C', 'make_r20_closer_dc_seat'), ('r23', 'R23', 'make_r23_seat'))]
each = pytest.mark.parametrize('cfg,release,arm,factory', CONFIGS, ids=['r22', 'r23'])


@each
def test_two_arms_differ_only_in_look_ahead(cfg, release, arm, factory):
    control, look = cfg['matchups']
    assert control['candidate'].endswith(f'{factory}:{la.STEM}')
    assert look['candidate'] == f'{oa.LOOK_MODULE}make_{release}_look_seat:{la.STEM}'
    assert control['opponents'] == look['opponents'] == ['plugin:tools.openhex.goodsettler_accel:make:uniform'] * 3
    gate, = cfg['gates']
    assert (gate['candidate'], gate['control'], gate['min_lcb']) == ('gs-look', f'gs-{release}', 0.0)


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


@each
def test_only_c02v_and_the_known_factory_are_admitted(cfg, release, arm, factory):
    spec = cfg['matchups'][1]['candidate']
    assert oa._look(spec) == arm and oa._swap_seat(spec)[0] == la.STEM
    for bad in (spec.replace('value-c02v', 'value-c01vm'), spec.replace(f'make_{release}_look_seat', 'make_other_seat')):
        with pytest.raises(oa.AdmissionRefused):
            oa._swap_seat(bad)


def test_a_minute_line_names_the_oldest_game_still_out(monkeypatch, capsys):
    from concurrent.futures import Future, ProcessPoolExecutor
    import time
    plain = ProcessPoolExecutor.submit
    monkeypatch.setattr(oa, 'PROGRESS_SECONDS', .02)
    made = []

    def fake(pool, fn, *args):
        made.append(Future())
        return made[-1]
    monkeypatch.setattr(ProcessPoolExecutor, 'submit', fake)
    with oa.progress_lines('gs-look'):
        for seed in (71, 72, 73):
            ProcessPoolExecutor.submit(None, None, (seed, 0))
        made[0].set_result(1)
        made[2].set_result(1)
        time.sleep(.2)
    assert ProcessPoolExecutor.submit is fake is not plain
    assert 'arena gs-look: 2/3 games back, 0 min, first still out: ((72, 0),)' in capsys.readouterr().err
