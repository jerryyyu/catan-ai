"""The R17 + DC declaration (experiments/r17-dc.json).

* the candidate is ``make_r16_vh_to_dc_seat`` (R17 + DC, RB off) and the control is the Release 17 candidate seat
  (``make_r16_vh_to_seat``, the candidate of r17-heldout);
* it mirrors r17-heldout (fields, precision, artifacts, bar) with fresh seeds and power >= 0.8 at +2 pp;
* the launch condition reads r17-heldout's verdict, records its sha256 and refuses (rc 3) unless F-crl passed."""
import hashlib
import json
from pathlib import Path
import subprocess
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
TO_DC = f'{cli.SWAP_MODULE}make_r16_vh_to_dc_seat:{T15C}'
TO = f'{cli.SWAP_MODULE}make_r16_vh_to_seat:{T15C}'
CRL = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'
AVOID = [(17900000, 17911527), (17800000, 17805127), (17700000, 17730727), (17600000, 17612551),
         (17500000, 17519479), (9100000, 9199999)]


def _load(name):
    return json.loads((EXP / name).read_text())


def _matchups(cfg):
    return {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']}


def test_candidate_is_r17_plus_dc_and_control_is_r17():
    cfg, r17 = _load('r17-dc.json'), _load('r17-heldout.json')
    got = _matchups(cfg)
    assert got == {'crl-arm': (TO_DC, [CRL] * 3), 'crl-ctl': (TO, [CRL] * 3),
                   'prod-arm': (TO_DC, [TO] * 3), 'prod-ctl': (TO, [TO] * 3)}
    assert _matchups(r17)['crl-arm'][0] == TO   # the R17 candidate r17-heldout confirms
    assert seat.VH_BASES[seat.FACTORY_BASES['make_r16_vh_to_dc_seat']] == 'to_dc'
    assert cli._swap_seat(TO_DC) == (T15C, f'{seat.R16_BASE}_vh_to_dc')
    assert cli._swap_seats(cfg) == sorted([TO, TO_DC]) and cli._ours_policies(cfg) == []


def test_mirrors_r17_heldout_with_the_plus_one_bar():
    cfg, r17 = _load('r17-dc.json'), _load('r17-heldout.json')
    for key in ('kind', 'role', 'tiles_dtype', 'tiles_accel', 'max_actions', 'ladder_config', 'artifacts',
                'analysis', 'pairing', 'gate_rule', 'source', 'multiplicity'):
        assert cfg[key] == r17[key], key
    assert cfg['status'] == 'ready' and cfg['fields']['F-crl'] == r17['fields']['F-crl']
    (gate,) = cfg['gates']
    (want,) = r17['gates']
    assert {k: v for k, v in gate.items() if k != 'meaning'} == {k: v for k, v in want.items() if k != 'meaning'}
    assert [(r['candidate'], r['control']) for r in cfg['reported']] == [('prod-arm', 'prod-ctl')]


def test_seeds_are_fresh_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load('r17-dc.json')
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    assert (first, n) == (18000000, 2816) and qual['seed'] == first + 4 * n and qual['games'] == 8
    lo, hi = first, qual['seed'] + qual['games'] - 1
    _, hits = check_seed_blocks.overlaps(lo, hi, tree=ROOT, own=('r17-dc.json',))
    assert hits == []
    assert all(hi < a or lo > z for a, z in AVOID)
    for name in ('value-heuristics-r16-dev.json', 'r17-heldout.json'):
        a, m = _load(name)['seeds']
        assert a + 4 * m <= lo or a >= hi + 1, name
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    assert power['gates']['F-crl']['point_threshold'] == cfg['power'][f'point_threshold_at_{n}']


def _check_code(cfg):
    cmd = cfg['admission']['launch_check']
    assert cmd.startswith('python -c "') and cfg['launch_condition']['verdict_path'] in cmd
    return cmd[len('python -c "'):cmd.rindex('" ')]


@pytest.mark.parametrize('verdict,f_crl,name,rc', [('PASS', True, 'r17-heldout', 0), ('FAIL', False, 'r17-heldout', 3),
                                                   ('PASS', True, 'r16-heldout', 3), ('FAIL', True, 'r17-heldout', 3)])
def test_launch_check_requires_the_r17_f_crl_pass_and_records_its_sha(tmp_path, verdict, f_crl, name, rc):
    cfg = _load('r17-dc.json')
    assert cfg['launch_condition']['verdict_path'].endswith('catan-ai-r17/runs/r17-heldout-v1/verdict.json')
    body = json.dumps({'kind': 'openhex-arena-verdict', 'name': name, 'verdict': verdict,
                       'gates': {'F-crl': {'point': .012, 'lcb': .001, 'pass': f_crl}}}).encode()
    src, out = tmp_path / 'verdict.json', tmp_path / 'launch.json'
    src.write_bytes(body)
    got = subprocess.run([sys.executable, '-c', _check_code(cfg), str(src), str(out)], capture_output=True)
    assert got.returncode == rc, got.stderr
    rec = json.loads(out.read_text())
    assert rec['sha256'] == hashlib.sha256(body).hexdigest() and rec['launch_allowed'] is (rc == 0)
    assert rec['verdict_path'] == str(src)


def test_missing_verdict_refuses(tmp_path):
    got = subprocess.run([sys.executable, '-c', _check_code(_load('r17-dc.json')), str(tmp_path / 'none.json'),
                          str(tmp_path / 'launch.json')], capture_output=True)
    assert got.returncode != 0 and not (tmp_path / 'launch.json').exists()
