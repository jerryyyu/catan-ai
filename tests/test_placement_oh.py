"""P1OH declaration and gate wiring (experiments/placement-oh.json, scripts/placement_oh_gate.py): the declaration
binds its roots, arms and the P1 init digest; the gate compares every arm with P1 on the same rows."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

import placement_oh_gate as gate  # noqa: E402

CFG = json.loads((ROOT / 'experiments' / 'placement-oh.json').read_text())
P1_DECL = json.loads((ROOT / 'experiments' / 'placement-value.json').read_text())
P1_META = json.loads((ROOT / 'checkpoints' / 'value_tiles_va_p1.meta.json').read_text())


def test_declaration_binds_p1_as_init_and_reference():
    from catan_ai.value_arms_serving import PLACEMENT_ARMS, RELEASE_NPZ
    ref = CFG['reference']
    assert ref['pt_sha256'] == P1_META['pt_sha256'] == PLACEMENT_ARMS['p1']
    assert ref['npz_sha256'] == P1_META['npz_sha256'] == RELEASE_NPZ['p1']
    assert ref['pt'] == 'placement-value-v1/p1.pt'
    assert gate.check_reference(CFG) == ref
    assert all(spec['init_from'] == 'reference' for spec in CFG['arms'].values())


def test_a_non_p1_reference_is_refused():
    from catan_ai.value_arms_serving import RELEASE_NPZ
    t9 = json.loads((ROOT / 'experiments' / 'value-oh1.json').read_text())['reference']
    with pytest.raises(ValueError):
        gate.check_reference({**CFG, 'reference': {**t9, 'npz_sha256': RELEASE_NPZ['t9']}})
    with pytest.raises(ValueError):
        gate.check_reference({**CFG, 'reference': {**CFG['reference'], 'npz_sha256': RELEASE_NPZ['t9']}})


def test_declaration_binds_roots_to_their_data_declarations():
    pytest.importorskip('numpy')
    import value_arms as va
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
    import value_arms as va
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


def parts(gain, fork, onp):
    return {'openhex_setup': {'lcb_1pct': gain, 'auc_new': .6}, 'setupfork': {'lcb_1pct': fork},
            'setup_onpolicy': {'lcb_1pct': onp}}


@pytest.mark.parametrize('values,expected', [
    ((0.001, -0.009, -0.009), True),
    ((0.0, -0.009, -0.009), False),       # the gain bound must be strictly above 0
    ((0.02, -0.011, 0.0), False),         # forgetting on the counterfactual setup test
    ((0.02, 0.0, -0.0101), False),        # forgetting on natural setup positions
])
def test_verdict_applies_the_declared_bars(values, expected):
    checks, passed = gate.verdict(CFG['gate'], parts(*values))
    assert passed is expected
    assert set(checks) == {'openhex_setup_gain', 'setupfork_noninferior', 'setup_onpolicy_noninferior'}


def test_verdict_is_null_when_a_part_is_missing_or_smoke():
    p = parts(.01, 0., 0.)
    del p['setupfork']
    assert gate.verdict(CFG['gate'], p)[1] is None
    assert gate.verdict(CFG['gate'], parts(.01, 0., 0.), smoke=True)[1] is None


def test_selection_prefers_higher_openhex_auc_and_ties_to_the_anti_forgetting_arm():
    def r(arm, auc, ok=True):
        return {'arm': arm, 'pass': ok, 'parts': {'openhex_setup': {'auc_new': auc}}}
    assert gate.select_arm([r('p1oh_a', .61), r('p1oh_b', .62)]) == 'p1oh_b'
    assert gate.select_arm([r('p1oh_a', .62), r('p1oh_b', .62)]) == 'p1oh_a'
    assert gate.select_arm([r('p1oh_a', .70, False), r('p1oh_b', .62)]) == 'p1oh_b'
    assert gate.select_arm([r('p1oh_a', .70, False)]) is None


def test_gate_scores_each_arm_against_p1_predictions_on_the_same_rows():
    """Synthetic: the reference column of every part is P1's prediction on those rows; a model equal to P1 has a zero
    difference and fails the gain bar; one that ranks better passes it."""
    np = pytest.importorskip('numpy')
    from value_arms_gate import paired_auc
    rng = np.random.default_rng(0)
    games = np.repeat(np.arange(300), 8)
    y = np.zeros(len(games))
    for g in range(300):
        y[g * 8 + rng.choice(4, 1)[0] * 2 + np.array([0, 1])] = 1   # one winning seat per game, two setup rows
    truth = y + rng.normal(0, 1.2, len(y))
    p1 = truth + rng.normal(0, 1.5, len(y))
    better = truth + rng.normal(0, .3, len(y))
    same = paired_auc(p1, p1, y, games)
    assert same['diff'] == 0 and gate.verdict(CFG['gate'], {'openhex_setup': same, 'setupfork': same,
                                                            'setup_onpolicy': same})[1] is False
    up = paired_auc(better, p1, y, games)
    assert up['auc_ref'] == same['auc_ref'] and up['lcb_1pct'] > 0
    assert gate.verdict(CFG['gate'], {'openhex_setup': up, 'setupfork': same, 'setup_onpolicy': same})[1] is True
