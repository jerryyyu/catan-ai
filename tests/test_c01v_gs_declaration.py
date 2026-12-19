"""The cycle-1 value-net GoodSettler-table DEV declaration (experiments/c01v-gs-dev.json).

* both arms are Release 19's fast v3 seat (make_r16_vp_to_v3_fast_seat), identical except for the value net: the
  candidate on the learning-loop cycle-1 export checkpoints/value-c01v, the control on t16v3, each against three
  qualified accel GoodSettler seats;
* value-c01v is a PINS_V3 stem whose pins match the committed meta (the npz itself stays local);
* it mirrors r19-h2-gs-dev / gs-table-t18 (role, analysis, pairing, bar) with the +1.0 pp / LB > 0 gate at alpha .05;
* its seeds are disjoint from every block of this tree and from the learning loop's reservation, and its power reaches
  0.8 at +2 pp, sigma .236."""
import hashlib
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
NAME = 'c01v-gs-dev.json'
C01V = 'checkpoints/value-c01v'
T16V3 = 'checkpoints/value-t16v3'
CAND = f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:{C01V}'
CTL = f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:{T16V3}'
GSA = f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_arms_differ_only_in_the_value_net():
    cfg = _load(NAME)
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == {
        'gs-c01v': (CAND, [GSA] * 3), 'gs-t16v3': (CTL, [GSA] * 3)}
    base = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
    assert cli._swap_seat(CAND) == (C01V, base) and cli._swap_seat(CTL) == (T16V3, base)
    assert cli._swap_seats(cfg) == sorted([CAND, CTL]) and cli._ours_policies(cfg) == []
    assert cli._goodsettler_accel_seats(cfg) == [GSA]


def test_c01v_is_pinned_to_its_committed_meta():
    cfg = _load(NAME)
    arm, npz, meta_sha, pt = seat.PINS_V3[C01V]
    raw = (ROOT / f'{C01V}.meta.json').read_bytes()
    meta = json.loads(raw)
    assert arm == 'loop_c01_value' == meta['value_arm'] and meta['encoder'] == 'v3'
    assert hashlib.sha256(raw).hexdigest() == meta_sha and meta['npz_sha256'] == npz and meta['pt_sha256'] == pt
    assert pt.startswith('e9e499332feffa5f') and meta['parity_max_abs_diff'] < 1e-5
    assert meta['shapes'] == json.loads((ROOT / f'{T16V3}.meta.json').read_text())['shapes']
    assert cfg['artifacts']['value_c01v'] == {'stem': C01V, 'npz_sha256': npz, 'meta_sha256': meta_sha}
    assert C01V not in seat.PINS


def test_accel_runtime_is_the_qualified_build():
    block = _load(NAME)['goodsettler_accel_runtime']
    records = {r['binary_sha256']: r for r in json.loads(cli.GOODSETTLER_ACCEL_QUALIFIED.read_text())['qualified']}
    record = records[block['binary_sha256']]
    assert record['verdict'] == 'PASS' and record['accel_source_sha256'] == block['source_sha256']
    assert block['binary_sha256'].startswith('7602641203b7fe9c') and block['purpose'] != 'qualification'


def test_mirrors_the_gs_table_template_with_the_dev_bar():
    cfg, t18, held = _load(NAME), _load('gs-table-t18.json'), _load('v3-heldout-r18.json')
    for key in ('kind', 'role', 'role_note', 'analysis', 'pairing', 'source', 'multiplicity', 'max_actions',
                'ladder_config'):
        assert cfg[key] == t18[key], key
    for key in ('tiles_dtype', 'tiles_accel'):
        assert cfg[key] == held[key], key
    assert {k: v for k, v in cfg['artifacts'].items() if k != 'value_c01v'} == held['artifacts']
    assert cfg['status'] == 'ready' and 'Codex PASS' in cfg['status_note'] and 'REFUSED' in cfg['float32_refusal_finding']
    assert cfg['tiles_qualification']['near_tie'] == {'tolerance': 1e-6, 'max_games': 1}
    (gate,), (t18_gate,) = cfg['gates'], t18['gates']
    assert (gate['field'], gate['candidate'], gate['control']) == ('F-gs', 'gs-c01v', 'gs-t16v3')
    assert (gate['min_point'], gate['min_lcb'], gate['max_p95_ms'], gate['max_rejected']) == (0.01, 0.0, 2000, 0)
    assert (gate['min_point'], gate['min_lcb'], gate['alternative']) == (
        t18_gate['min_point'], t18_gate['min_lcb'], t18_gate['alternative'])
    assert gate['planning_sigma'] == cfg['power']['planning_sigma'] == 0.236
    assert cfg['amendments'] == [] and cfg['reported'] == [] and cfg['family']['siblings'] == ['c01v-gs-dev']
    adm = cfg['admission']
    assert 'runs/c01v-gs-dev-v1' in adm['launch']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict'))
    assert 'PLACEHOLDER' not in json.dumps(cfg)


def test_seeds_are_fresh_outside_the_loop_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (19700000, 1024) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first'] or first > plan['range_last']
    for path in sorted((EXP / 'loop' / 'c01').glob('*.json')):
        blocks = check_seed_blocks.declared(json.loads(path.read_text()), [], path.name)
        seeds = json.loads(path.read_text()).get('seeds') or {}
        for key in ('dev_seeds', 'heldout_seeds'):
            if isinstance(seeds.get(key), list):
                s, k = seeds[key]
                blocks.append((s, s + 4 * k - 1, f'{path.name}:{key}'))
        assert all(hi < first or lo > last for lo, hi, _ in blocks), path.name
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['pass_probability_at_alternative'] >= 0.8
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 896]))
    assert cfg['cost'].endswith('= 8,192 games.') and 2 * 4 * n == 8192
