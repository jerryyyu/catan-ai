"""The R19 K-world screen declaration at the GoodSettler table (experiments/r19-kworld-gs-dev.json).

* arms K=4 and K=16 (``make_r19_kw{4,16}_seat`` on t16v3) against the shared Release 19 control
  (``make_r16_vp_to_v3_seat``), each vs three stock GoodSettler seats; every seat routes as a value-swap seat;
* two gates at +1.0 pp / LB > 0 with Bonferroni (multiplicity 2, alpha .025), planned at sigma 0.236;
* the only pre-authorized amendment is the GoodSettler backend swap;
* seeds disjoint from every block of this tree, below the next declared block, and powered (joint >= 0.8)."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import check_seed_blocks  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402

NAME = 'r19-kworld-gs-dev.json'
T16V3 = 'checkpoints/value-t16v3'
GS = 'plugin:tools.openhex.goodsettler:make:uniform'
KW4, KW16 = (f'{cli.SWAP_MODULE}make_r19_kw{k}_seat:{T16V3}' for k in (4, 16))
CTL = f'{cli.SWAP_MODULE}make_r16_vp_to_v3_seat:{T16V3}'


def _cfg():
    return json.loads((ROOT / 'experiments' / NAME).read_text())


def test_arms_share_the_release_19_control_at_the_gs_table():
    cfg = _cfg()
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == {
        'gs-kw4': (KW4, [GS] * 3), 'gs-kw16': (KW16, [GS] * 3), 'gs-ctl': (CTL, [GS] * 3)}
    assert cli._swap_seat(KW4) == (T16V3, f'{seat.R19_BASE}@kw4b4x5')
    assert cli._swap_seat(KW16) == (T16V3, f'{seat.R19_BASE}@kw16b4x5')
    assert cli._swap_seat(CTL) == (T16V3, seat.R19_BASE)
    assert cli._swap_seats(cfg) == sorted([KW4, KW16, CTL]) and cli._ours_policies(cfg) == []
    pin = seat.PINS_V3[T16V3]
    assert cfg['artifacts']['value_t16v3'] == {'stem': T16V3, 'npz_sha256': pin[1], 'meta_sha256': pin[2]}
    assert cfg['status'] == 'ready' and cfg['amendments'] == [] and 'goodsettler_accel' in cfg['amendment_rule']
    assert (cfg['tiles_dtype'], cfg['tiles_accel']) == ('float32', True)


def test_two_bonferroni_gates_at_the_standard_bar():
    cfg = _cfg()
    assert cfg['multiplicity'] == 2 and cfg['analysis'] == {'alpha': 0.025, 'variance_floor': 0.25}
    gates = {g['candidate']: g for g in cfg['gates']}
    assert set(gates) == {'gs-kw4', 'gs-kw16'} and len({g['field'] for g in cfg['gates']}) == 2
    for g in gates.values():
        assert g['control'] == 'gs-ctl'
        assert (g['min_point'], g['min_lcb'], g['max_p95_ms'], g['max_rejected']) == (0.01, 0.0, 2000, 0)
        assert (g['alternative'], g['planning_sigma']) == (0.02, 0.236)
    assert cfg['power']['planning_sigma'] == 0.236 and 'before any game' in cfg['bar_justification']


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _cfg()
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (19200000, 2048) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=(NAME,))
    assert hits == [] and hi < 19810000 and lo > 19170002   # below goodsettler-legality-v2, above the latency games
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-gs']['point_threshold'] == cfg['power']['point_threshold_at_2048']
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 1024]))
