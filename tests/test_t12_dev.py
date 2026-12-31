"""The T12 self screens: bound pins, power and multiplicity."""
import json
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('t12a', 't12b', 't12s')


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
