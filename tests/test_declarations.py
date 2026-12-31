"""Every committed arena declaration, checked by one set of rules. A new screen needs no test file of its own."""
import hashlib
import json
from pathlib import Path

import pytest

from scripts.check_seed_blocks import overlaps
from scripts.openhex_arena import GOODSETTLER_ACCEL_QUALIFIED
from scripts.value_swap_seat import PINS as V2_PINS, PINS_V3
from tools.openhex import arena

ROOT = Path(__file__).resolve().parents[1]
ARENA = sorted(p for p in (ROOT / 'experiments').glob('*.json')
               if isinstance(c := json.loads(p.read_text()), dict) and c.get('kind') == 'openhex-arena')
PINS = V2_PINS | PINS_V3
GATED = [p for p in ARENA if json.loads(p.read_text()).get('gates')]
# Finished screens that declared the same seeds on purpose: one set of games, read twice.
SHARED_SEEDS = {frozenset({'joint-172-direct-contrast.json', 'joint-172-hybrid158.json'}),
                frozenset({'gs-accel-equivalence.json', 'gs-accel-qualification.json'})}


def test_there_are_declarations():
    assert len(ARENA) >= 80 and len(GATED) >= 60


@pytest.mark.parametrize('path', ARENA, ids=lambda p: p.stem)
def test_a_declaration_is_valid(path):
    arena.load_config(path)


@pytest.mark.parametrize('path', GATED, ids=lambda p: p.stem)
def test_a_screen_is_powered_and_its_seeds_are_its_own(path):
    config = json.loads(path.read_text())
    assert arena.check_power(config)['joint'] >= config['power']['power']
    first, count = config['seeds']
    clashes = {name for *_, name in overlaps(first, first + count - 1, tree=ROOT, own=(path.name,))[1]}
    assert all(frozenset({path.name, name}) in SHARED_SEEDS for name in clashes), clashes


def test_a_predeclared_screen_never_launches(tmp_path):
    from scripts import openhex_arena
    copy = tmp_path / 'declaration.json'
    copy.write_text(json.dumps(json.loads(GATED[0].read_text()) | {'status': 'predeclared'}))
    assert openhex_arena.run(copy, tmp_path / 'out', 1, (0, 1), None, True) == 2
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('stem', PINS)
def test_a_value_net_pin_matches_its_committed_metadata(stem):
    arm, npz, meta_sha, pt = PINS[stem]
    raw = (ROOT / f'{stem}.meta.json').read_bytes()
    meta = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == meta_sha
    assert (meta['value_arm'], meta['npz_sha256'], meta['pt_sha256']) == (arm, npz, pt)


def test_accelerated_goodsettler_screens_name_a_qualified_build():
    qualified = {r['binary_sha256']: r for r in json.loads(GOODSETTLER_ACCEL_QUALIFIED.read_text())['qualified']}
    blocks = [c['goodsettler_accel_runtime'] for c in map(json.loads, (p.read_text() for p in GATED))
              if c.get('goodsettler_accel_runtime', {}).get('purpose', 'qualification') != 'qualification']
    assert blocks
    for block in blocks:
        record = qualified[block['binary_sha256']]
        assert (record['verdict'], record['accel_source_sha256']) == ('PASS', block['source_sha256'])
