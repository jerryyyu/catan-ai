import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import joint_hybrid158, joint_u158  # noqa: E402
from tools.openhex.arena import AdmissionRefused, check_power  # noqa: E402


def test_hybrid158_production_frozen_field_and_power():
    def read(name):
        return json.loads(joint_hybrid158.SPEC.with_name(f'joint-172-{name}.json').read_bytes())

    cfg, base = read('hybrid158-production'), read('prior-confirm')
    hybrid = joint_hybrid158.config()
    for key in ('fit', 'fit_revision', 'artifacts', 'reference_fit', 'picker', 'reported'):
        assert cfg[key] == hybrid[key]
    assert cfg['artifacts']['joint'] == json.loads(joint_u158.spec('production').read_bytes())['artifacts']['joint']
    assert cfg['artifacts']['original'] == base['artifacts']['joint']
    assert cfg['reference_fit'] == base['fit']
    for key in ('ladder_config', 'max_actions', 'picker', 'gates', 'power'):
        assert cfg[key] == base[key]
    assert cfg['matchups'] == [dict(arm, opponents=base['matchups'][0]['opponents'])
                               for arm in hybrid['matchups']]
    assert cfg['matchups'][1] == base['matchups'][1]
    assert cfg['matchups'][2] == dict(base['matchups'][0], name='original')
    assert cfg['seeds'] == [14980000, 1024]
    assert cfg['multiplicity'] == 16 and cfg['analysis'] == dict(alpha=.05/16, variance_floor=.25)
    assert check_power(cfg)['joint'] >= .80
    with pytest.raises(AdmissionRefused):
        check_power(dict(cfg, seeds=[14980000, 384]))
