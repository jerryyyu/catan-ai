"""P1OH declaration and gate wiring (experiments/placement-oh.json, scripts/placement_oh_gate.py): the declaration
binds its roots, arms and the P1 init digest; the gate compares every arm with P1 on the same rows."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


CFG = json.loads((ROOT / 'experiments' / 'placement-oh.json').read_text())
P1_DECL = json.loads((ROOT / 'experiments' / 'placement-value.json').read_text())


def test_declaration_binds_roots_to_their_data_declarations():
    pytest.importorskip('numpy')
    from scripts import value_arms as va
    roots = CFG['roots']
    oh = roots['openhex_setup']
    assert oh['declaration'] == 'openhex-setup-rows-v1.json' and oh['shards'] == 'openhex-setup-rows-v1'
    data = json.loads((ROOT / 'experiments' / oh['declaration']).read_text())
    assert oh['pin']['openhex_commit'] == data['openhex']['reference_engine'].split()[1]
    assert oh['pin']['game_ids_sha256'] == data['roots'][0]['game_ids_sha256']
    assert oh['pin']['test_ids_sha256'] == data['roots'][0]['test_ids_sha256']
    for name in ('setup_onpolicy', 'setupfork'):        # P1's own setup roots, exactly as P1 declared them
        assert roots[name] == P1_DECL['roots'][name]
    for arm in CFG['arms']:
        va.arm_spec(CFG, arm)                             # declared keys, roots and samples are valid
    assert CFG['selection'] == ['openhex_setup']
    assert set(CFG['gate']['tests']) == {'openhex_setup', 'setupfork', 'setup_onpolicy'}


def test_arms_are_the_declared_anti_forgetting_and_openhex_only_fine_tunes():
    a, b = CFG['arms']['p1oh_a'], CFG['arms']['p1oh_b']
    assert a['data'] == ['openhex_setup', 'setup_onpolicy'] and b['data'] == ['openhex_setup']
    assert a['sample'] == {'setup_onpolicy': 12512}
    assert CFG['common']['learning_rate'] < P1_DECL['common']['learning_rate']
    assert CFG['gate']['tests'] == {'openhex_setup': 0.0, 'setupfork': -0.01, 'setup_onpolicy': -0.01}


def test_check_roots_admits_the_openhex_setup_pin(tmp_path):
    pytest.importorskip('numpy')
    from scripts import value_arms as va
    data = json.loads((ROOT / 'experiments' / 'openhex-setup-rows-v1.json').read_text())
    root = tmp_path / 'openhex-setup-rows-v1'
    root.mkdir()
    sealed = {'config': data, 'openhex': {'commit': CFG['roots']['openhex_setup']['pin']['openhex_commit']},
              'game_ids_sha256': data['roots'][0]['game_ids_sha256'], 'test_ids_sha256': data['roots'][0]['test_ids_sha256']}
    (root / 'DONE.json').write_text(json.dumps(sealed))
    assert va.check_roots(CFG, tmp_path, ['openhex_setup'])['openhex_setup'][1] == data['split']
    (root / 'DONE.json').write_text(json.dumps({**sealed, 'openhex': {'commit': 'f' * 40}}))
    with pytest.raises(ValueError):
        va.check_roots(CFG, tmp_path, ['openhex_setup'])
    (root / 'DONE.json').write_text(json.dumps({**sealed, 'test_ids_sha256': '0' * 64}))
    with pytest.raises(ValueError):
        va.check_roots(CFG, tmp_path, ['openhex_setup'])
