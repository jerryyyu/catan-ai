"""The loop-1 declaration of the joint policy + value network (experiments/joint-pv-loop1-gs.json)."""
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]

from scripts import openhex_arena as cli  # noqa: E402
from tools.openhex import arena  # noqa: E402

CFG = json.loads((ROOT / 'experiments/joint-pv-loop1-gs.json').read_text())
GATES = {g['field']: g for g in CFG['gates']}


def test_arms_are_the_joint_policy_the_joint_search_and_release_21():
    arena.validate_config(CFG)
    arms = {m['name']: m for m in CFG['matchups']}
    assert [cli._joint(arms[n]['candidate']) for n in ('gs-policy', 'gs-search', 'gs-search-c01vm', 'gs-r21')] == [
        'policy', 'search', 'search-c01vm', None]
    assert set(GATES) == {'F-search-gain', 'F-loop-turn'}   # the c01vm-value arm is reported, never gated
    assert not any('gs-search-c01vm' in (g['candidate'], g['control']) for g in GATES.values())
    assert cli._closer_arm(arms['gs-r21']['candidate']) == 'C'
    assert all(m['opponents'] == [f'{cli.GOODSETTLER_ACCEL_SEAT}:uniform'] * 3 for m in arms.values())
    assert len({cli._swap_seat(arms[n]['candidate'])[0] for n in ('gs-policy', 'gs-search')}) == 1


def test_every_alternative_is_above_its_bar_and_the_joint_power_holds():
    for g in GATES.values():
        assert g['alternative'] > max(g['min_point'] or 0, g['min_lcb'])
    assert (GATES['F-search-gain']['candidate'], GATES['F-search-gain']['control']) == ('gs-search', 'gs-policy')
    assert (GATES['F-loop-turn']['candidate'], GATES['F-loop-turn']['control']) == ('gs-search', 'gs-r21')
    record = arena.check_power(CFG)
    assert record['joint'] >= CFG['power']['power'] == .8
    tight = {**CFG, 'gates': [dict(GATES['F-search-gain'], alternative=.02), GATES['F-loop-turn']]}
    with pytest.raises(arena.AdmissionRefused):   # an alternative at the point bar passes only half the time
        arena.check_power(tight)


def test_the_joint_artifact_is_pinned_to_its_committed_metadata():
    pin = next(a for a in CFG['artifacts'].values() if a['stem'].startswith(cli.JOINT_STEMS))
    raw = (ROOT / f'{pin["stem"]}.meta.json').read_bytes()
    assert arena._sha256(ROOT / f'{pin["stem"]}.meta.json') == pin['meta_sha256']
    assert json.loads(raw)['npz_sha256'] == pin['npz_sha256']


def test_the_qualification_block_is_outside_the_arena_block():
    first, count = CFG['seeds']
    q = CFG['tiles_qualification']
    assert q['seed'] >= first + 4 * count and first >= 28_000_000
