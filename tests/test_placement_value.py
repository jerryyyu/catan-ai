import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DECL = json.loads((ROOT / 'experiments' / 'placement-value.json').read_text())


def test_declarations_are_consistent():
    for root in DECL['roots'].values():
        assert (ROOT / 'experiments' / root['declaration']).exists()
    assert set(DECL['arms']['p1']['data']) == set(DECL['roots'])
    va = json.loads((ROOT / 'experiments' / 'value-arms.json').read_text())
    assert DECL['common'] == va['common'] and DECL['served_reference']['pt_sha256'] == va['reference']['pt_sha256']
    for name, src in (('setup-v2-100k', 'value-v2-100k'), ('setup-v2-tiles', 'value-v2-tiles')):
        a, b = (json.loads((ROOT / 'experiments' / f'{n}.json').read_text()) for n in (name, src))
        assert a['roots'] == b['roots'] and a['split'] == b['split'] and a['point'] == 'setup'
