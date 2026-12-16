"""The Release 17 held-out declaration (experiments/r17-heldout.json).

* the R17 candidate is exactly the TO seat of value-heuristics-r16-dev (``value_swap_seat.make_r16_vh_to_seat``: the
  Release 16 seat with only the 'to' value-heuristic arm in front; RB and DC off) and the control is the Release 16
  release seat (``make_r15_ta_value_seat``, the base ``openhex_daemon --release r16`` serves);
* it mirrors r16-heldout (fields, lineups, precision, artifacts) with the +1.0 pp / LB > 0 bar at alpha .05;
* its seeds are disjoint from every block of this tree and its power reaches 0.8 at +2 pp."""
import json
from pathlib import Path
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import check_seed_blocks  # noqa: E402
from scripts import openhex_arena as cli  # noqa: E402
from scripts import value_swap_seat as seat  # noqa: E402

EXP = ROOT / 'experiments'
T15C = 'checkpoints/value-t15c'
TO = f'{cli.SWAP_MODULE}make_r16_vh_to_seat:{T15C}'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def _load(name):
    return json.loads((EXP / name).read_text())


def _matchups(cfg):
    return {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}


def test_r17_candidate_is_the_dev_to_seat_and_control_is_release_16():
    cfg, dev, r16 = _load('r17-heldout.json'), _load('value-heuristics-r16-dev.json'), _load('r16-heldout.json')
    got, dev_m = _matchups(cfg), _matchups(dev)
    assert got == {'crl-arm': (TO, [CRL] * 3), 'crl-ctl': (R16, [CRL] * 3),
                   'prod-arm': (TO, [R16] * 3), 'prod-ctl': (R16, [R16] * 3)}
    assert dev_m['crl-to'] == got['crl-arm'] and dev_m['crl-ctl'] == got['crl-ctl']
    assert _matchups(r16)['crl-arm'][0] == R16   # the Release 16 seat r16-heldout confirmed
    assert seat.FACTORY_BASES['make_r16_vh_to_seat'] == f'{seat.R16_BASE}_vh_to'
    assert seat.VH_BASES[seat.FACTORY_BASES['make_r16_vh_to_seat']] == 'to'
    assert seat.FACTORY_BASES['make_r15_ta_value_seat'] == seat.R16_BASE
    assert cli._swap_seat(TO) == (T15C, f'{seat.R16_BASE}_vh_to') and cli._swap_seat(R16) == (T15C, seat.R16_BASE)
    assert cli._swap_seats(cfg) == sorted([R16, TO]) and cli._ours_policies(cfg) == []


def test_release_16_control_is_the_served_r16_seat():
    from scripts import openhex_daemon as daemon
    assert daemon.LADDER_SWAP_BASE['r16'] == seat.FACTORY_BASES['make_r15_ta_value_seat']
    assert daemon.LADDER_VALUE_SWAP['r16'] == T15C


def test_r17_mirrors_r16_heldout_with_the_plus_one_bar():
    cfg, r16 = _load('r17-heldout.json'), _load('r16-heldout.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts',
                'analysis', 'pairing', 'gate_rule', 'source', 'multiplicity'):
        assert cfg[key] == r16[key], key
    assert cfg['status'] == 'ready' and cfg['analysis'] == {'alpha': 0.05, 'variance_floor': 0.25}
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-arm', 'crl-ctl')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['alternative'], gate['planning_sigma']) == (0.02, 0.29)
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]


def test_r17_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load('r17-heldout.json')
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (17900000, 2880) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('r17-heldout.json',))
    assert hits == []
    for name in ('value-heuristics-r16-dev.json', 'r16-heldout.json'):
        other = _load(name)
        a, m = other['seeds']
        assert a + 4 * m <= lo or a >= hi + 1, name
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power']['point_threshold_at_2880']
    smaller = dict(cfg, seeds=[first, 1280])   # below the 1,300 the +2 pp convention needs
    with pytest.raises(Exception, match='underpowered'):
        check_power(smaller)


def _local_weights():
    pytest.importorskip('numpy')
    pytest.importorskip('torch')
    for name in ('u158', 'value_tiles_va_t12s', 'value_tiles_va_p1', 'value-t15c'):
        if not (ROOT / f'checkpoints/{name}.npz').exists():
            pytest.skip(f'local {name}.npz not installed')


def test_r17_planner_is_release_16_with_only_the_to_arm():
    _local_weights()
    r16 = seat.make_planner(T15C, random.Random(7), base=seat.R16_BASE)
    bot = seat.make_planner(T15C, random.Random(7), base=cli._swap_seat(TO)[1])
    assert bot.VH == 'to' and bot.TA == 'value' and bot.cfg == r16.cfg and bot.model is r16.model
    assert bot.rng.getstate() == r16.rng.getstate() and bot.joint_sha256 == r16.joint_sha256
    assert bot.admission_identity()['value_heuristics'].startswith('to')
    assert 'value_heuristics' not in r16.admission_identity()
