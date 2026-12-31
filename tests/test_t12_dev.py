"""T12 DEV screen (experiments/t12-dev.json): pinned DEV arms, never served, T9 parity, power and multiplicity."""
import hashlib
import json
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('t12a', 't12b', 't12s')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def active_binding(tmp_path, monkeypatch):
    """A backend-appropriate served economic binding (Codex HOLD on #117 @6c9f85a): under Python the committed
    checkpoint; under Cython a temporary parity-bound copy (committed weights, active source) with its bind
    receipt, selected explicitly, so the bare native pytest job needs no launcher-written local bind."""
    from catan_ai.engine import BACKEND
    monkeypatch.delenv('CATAN_PARAMETER_MODEL', raising=False)
    if BACKEND != 'cython':
        return None
    from catan_ai import local_checkpoint
    from catan_ai.experiments import source_files
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    raw = Path(SERVED_CHECKPOINT).read_bytes()
    data = dict(json.loads(raw), source=source_files())
    path = tmp_path / 'planner_parameter.cython.json'
    path.write_text(json.dumps(data))
    path.with_suffix('.receipt.json').write_text(json.dumps({
        'python_checkpoint_sha256': hashlib.sha256(raw).hexdigest(), 'checkpoint_sha256': _sha(path),
        'weights_identical': True, 'checkpoint': str(path)}))
    monkeypatch.setattr(local_checkpoint, 'CYTHON_PARAMETER_CHECKPOINT', path)
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))
    return path


BOUND_PINS = {  # bound 2026-12-11 before any game (PR #122): pt_sha256 = each arm's value-t12-v1 train receipt
    't12a': ('9f05ae03da7e70cc2f079c343008c35c960df9759837a3c76b510ab5a235d362',
             '2b3ea011844e6c386f295a58a4f9fdfafe80e9af6988a801a83c5f6201a78937'),
    't12b': ('9c46eb63de88426617148f2636a4a9d51a010f092b9d042c72d74217d65289f2',
             '3c80bca27d2985f9841ffa62b27184fcc0f12e391660895a7e6a54d94e81b7d4'),
    't12s': ('570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e',
             'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e')}


@pytest.mark.parametrize('arm', ARMS)
def test_committed_declarations_carry_their_bound_pins(arm):
    config = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    pt, npz = BOUND_PINS[arm]
    assert config['status'] == 'predeclared' and config['artifact'] == {**config['artifact'], 'arm': arm,
                                                                         'pt_sha256': pt, 'npz_sha256': npz}


@pytest.mark.parametrize('arm', ARMS)
def test_declaration_power_refuses_fewer_seeds(arm):
    from catan_ai.power import check_design
    config = json.loads((ROOT / 'experiments' / f't12-self-screen-{arm}.json').read_text())
    record = check_design(config)
    assert record['multiplicity'] == 3 and record['required_clusters'] == 747 and record['family_pass_probability'] >= .8
    for seeds in (746, 512):
        with pytest.raises(ValueError, match='underpowered'):
            check_design(dict(config, seeds_per_panel=seeds))
    siblings = [json.loads((ROOT / 'experiments' / f't12-self-screen-{a}.json').read_text()) for a in ARMS]
    strip = lambda c: {k: v for k, v in c.items() if k not in ('name', 'candidate', 'artifact', 'note')}
    assert all(strip(c) == strip(config) for c in siblings)  # same seeds, gates, power and alpha for every arm
