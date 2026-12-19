"""The value-target family GoodSettler-table DEV declaration (experiments/vt3-gs-dev.json).

* four arms of Release 19's fast v3 seat (make_r16_vp_to_v3_fast_seat), identical except for the value net: the three
  value-target exports of #625 (checkpoints/value-c01vm, value-c01vs, value-c01vms) and the shared control t16v3, each
  against three qualified accel GoodSettler seats;
* each new stem is a PINS_V3 stem whose pins match its committed meta (the npz itself stays local);
* a family of three gates against one control at alpha .05/3, the +1.0 pp / LB > 0 bar per arm;
* fresh seeds disjoint from every block of this tree and from the learning loop's reservation, and a joint power of
  at least 0.8 at +2 pp, sigma .248 (arena.check_power multiplies the three gates)."""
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
NAME = 'vt3-gs-dev.json'
ARMS = ('c01vm', 'c01vs', 'c01vms')
T16V3 = 'checkpoints/value-t16v3'
GSA = f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'


def _spec(stem):
    return f'{cli.FAST_V3_MODULE}make_r16_vp_to_v3_fast_seat:{stem}'


def _load(name):
    return json.loads((EXP / name).read_text())


def test_arms_differ_only_in_the_value_net():
    cfg = _load(NAME)
    want = {f'gs-{a}': (_spec(f'checkpoints/value-{a}'), [GSA] * 3) for a in ARMS}
    want['gs-t16v3'] = (_spec(T16V3), [GSA] * 3)
    assert {m['name']: (m['candidate'], m['opponents']) for m in cfg['matchups']} == want
    base = seat.FACTORY_BASES['make_r16_vp_to_v3_seat']
    for a in ARMS:
        assert cli._swap_seat(_spec(f'checkpoints/value-{a}')) == (f'checkpoints/value-{a}', base)
    assert cli._swap_seat(_spec(T16V3)) == (T16V3, base)
    assert cli._swap_seats(cfg) == sorted(spec for spec, _ in want.values()) and cli._ours_policies(cfg) == []
    assert cli._goodsettler_accel_seats(cfg) == [GSA]


@pytest.mark.parametrize('arm', ARMS)
def test_export_is_pinned_to_its_committed_meta(arm):
    cfg, stem = _load(NAME), f'checkpoints/value-{arm}'
    pin_arm, npz, meta_sha, pt = seat.PINS_V3[stem]
    raw = (ROOT / f'{stem}.meta.json').read_bytes()
    meta = json.loads(raw)
    assert pin_arm == arm == meta['value_arm'] and meta['encoder'] == 'v3' and meta['source_run'] == f'vt-{arm}'
    assert hashlib.sha256(raw).hexdigest() == meta_sha and meta['npz_sha256'] == npz and meta['pt_sha256'] == pt
    assert meta['parity_max_abs_diff'] < 1e-5
    assert meta['shapes'] == json.loads((ROOT / f'{T16V3}.meta.json').read_text())['shapes']
    assert cfg['artifacts'][f'value_{arm}'] == {'stem': stem, 'npz_sha256': npz, 'meta_sha256': meta_sha}
    assert stem not in seat.PINS


def test_family_of_three_with_the_dev_bar_per_arm():
    cfg, c01v = _load(NAME), _load('c01v-gs-dev.json')
    for key in ('kind', 'role', 'role_note', 'source', 'max_actions', 'ladder_config', 'tiles_dtype', 'tiles_accel',
                'goodsettler_accel_runtime', 'bridge'):
        assert cfg[key] == c01v[key], key
    assert {k: v for k, v in cfg['artifacts'].items() if not k.startswith('value_c01v')} == {
        k: v for k, v in c01v['artifacts'].items() if k != 'value_c01v'}
    assert cfg['status'] == 'ready' and cfg['amendments'] == [] and cfg['reported'] == []
    assert cfg['multiplicity'] == 3 and cfg['analysis'] == {'alpha': 0.05 / 3, 'variance_floor': 0.25}
    assert cfg['family']['siblings'] == [f'vt3-gs-dev:{a}' for a in ARMS]
    assert 'near_tie' not in cfg['tiles_qualification'] and 'near_tie_rule' not in cfg['tiles_qualification']
    assert [(g['field'], g['candidate'], g['control']) for g in cfg['gates']] == [
        (f'F-gs-{a}', f'gs-{a}', 'gs-t16v3') for a in ARMS]
    (ref,) = c01v['gates']
    for g in cfg['gates']:
        assert (g['min_point'], g['min_lcb'], g['max_p95_ms'], g['max_rejected'], g['alternative']) == (
            ref['min_point'], ref['min_lcb'], ref['max_p95_ms'], ref['max_rejected'], ref['alternative'])
        assert g['planning_sigma'] == cfg['power']['planning_sigma'] == 0.248
    adm = cfg['admission']
    assert all(NAME in adm[k] for k in ('admit_only', 'launch', 'verdict')) and 'runs/vt3-gs-dev-v1' in adm['launch']
    assert 'qwait-vt3' in adm['launch'] and 'QUEUE DONE vt-v4' in adm['launch'] and 'qwait-vt3-gate' in adm['launch']
    assert 'PLACEHOLDER' not in json.dumps(cfg)


def test_seeds_are_fresh_outside_the_loop_and_powered():
    from tools.openhex.arena import check_power
    cfg = _load(NAME)
    first, n = cfg['seeds']
    qual = cfg['tiles_qualification']
    last = qual['seed'] + qual['games'] - 1
    assert (first, n) == (23700000, 2048) and qual['seed'] == first + 4 * n and qual['games'] == 8
    _, hits = check_seed_blocks.overlaps(first, last, tree=ROOT, own=(NAME,))
    assert hits == []
    plan = json.loads((EXP / 'loop' / 'seed-plan.json').read_text())
    assert last < plan['range_first'] or first > plan['range_last']
    power = check_power(cfg)
    assert power['joint'] == cfg['power']['joint_pass_probability_at_alternative'] >= 0.8
    per = {k: v['pass_probability'] for k, v in power['gates'].items()}
    assert per == {f'F-gs-{a}': cfg['power']['gates'][f'F-gs-{a}'][f'pass_probability_at_{n}'] for a in ARMS}
    with pytest.raises(Exception, match='underpowered'):
        check_power(dict(cfg, seeds=[first, 1984]))
    assert cfg['cost'].endswith('= 32,768 games.') and 4 * 4 * n == 32768
