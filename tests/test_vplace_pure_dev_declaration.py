"""The P1-free value-placement DEV declaration (experiments/vplace-pure-dev.json).

* the candidate is ``make_r16_vpure_seat``, the gated control is vplace (#469's ``make_r16_vplace_seat``) and the
  reported control is Release 16, all on t15c against three catanrl-greedy seats with identical lineups;
* the gate is a non-inferiority test: paired LCB > -1.0 pp (no point bar), p95 <= 2 s, 0 rejected actions;
* it was conditional on vplace's held-out and is now 'ready' because that held-out PASSED (#469); the flip changed
  no bar, power or seed, and the arena still refuses a 'conditional' copy;
* its seeds are fresh (disjoint from this tree and from the blocks named in the brief) and its power reaches 0.8 at
  a true difference of 0, sigma .30."""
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

EXP = ROOT / 'experiments'
NAME = 'vplace-pure-dev.json'
T15C = 'checkpoints/value-t15c'
PURE = f'{cli.SWAP_MODULE}make_r16_vpure_seat:{T15C}'
VP = f'{cli.SWAP_MODULE}make_r16_vplace_seat:{T15C}'
R16 = f'{cli.SWAP_MODULE}make_r15_ta_value_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_arms_and_controls():
    cfg = _load(NAME)
    got = {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}
    assert list(got) == ['crl-vpure', 'crl-vplace', 'crl-r16']
    assert got == {'crl-vpure': (PURE, [CRL] * 3), 'crl-vplace': (VP, [CRL] * 3), 'crl-r16': (R16, [CRL] * 3)}
    dev = {m['name']: m['candidate'] for m in _load('value-placement-r16-dev.json')['matchups']}
    assert dev['crl-vplace'] == VP and dev['crl-ctl'] == R16
    assert seat.FACTORY_BASES['make_r16_vpure_seat'] == 'planner_hybrid_158k_d12_ta_value_vpure'
    assert cli._swap_seats(cfg) == sorted([PURE, VP, R16]) and cli._ours_policies(cfg) == []


def test_non_inferiority_gate_and_condition():
    cfg, dev = _load(NAME), _load('value-placement-r16-dev.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts', 'analysis',
                'multiplicity'):
        assert cfg[key] == dev[key], key
    (gate,) = cfg['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-crl', 'crl-vpure', 'crl-vplace')
    assert (gate['min_lcb'], gate['min_point'], gate['max_p95_ms'], gate['max_rejected']) == (-0.01, None, 2000, 0)
    assert (gate['alternative'], gate['planning_sigma']) == (0.0, 0.3) == (cfg['power']['alternative_effect'],
                                                                         cfg['power']['planning_sigma'])
    assert gate['alternative'] > gate['min_lcb']   # the alternative sits above the bar
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('crl-vpure', 'crl-r16'),
                                                                        ('crl-vplace', 'crl-r16')]
    assert cfg['status'] == 'ready' and 'vplace-heldout-r16' in cfg['launch_condition']
    assert '#469' in cfg['status_note'] and len(cfg['amendments']) == 2 and 'conditional -> ready' in cfg['amendments'][0] \
        and 'c6f68f7' in cfg['amendments'][1]


def test_the_arena_refuses_a_conditional_copy(tmp_path, capsys):
    path = tmp_path / NAME
    path.write_text(json.dumps(dict(_load(NAME), status='conditional')))
    assert cli.run(path, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert "status 'conditional'" in capsys.readouterr().err and not (tmp_path / 'out').exists()


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18300000, 5760) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=(NAME,))
    assert hits == []
    avoid = [(17500000, 18110247), (18200000, 18299999), (9100000, 9199999)]
    assert all(hi < a or lo > b for a, b in avoid)
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 5120]))
    assert cfg['cost'].endswith('= 69,120 games.') and 3 * 4 * n == 69120
    assert 0.8 <= check_power(dict(cfg, seeds=[first, 5568]))['joint'] < power['joint']   # 5,760 is a margin over 5,568
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 5504]))
    assert '--matchup crl-vpure --matchup crl-vplace' in cfg['runtime'] and '--only' not in cfg['runtime']
