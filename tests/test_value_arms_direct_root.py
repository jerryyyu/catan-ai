"""value-t12 on T13: training and gate code accept a scripts/direct_shards.py root (one-pass shards, the data
declaration doubling as the shard declaration) with the same checks as a reencode_v2 root."""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip('numpy')

from catan_ai.experiments import source_files  # noqa: E402
from catan_ai.parameter_planner import DEFAULT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import direct_shards  # noqa: E402
import train_value_v2  # noqa: E402
import value_arms as va  # noqa: E402


@pytest.fixture
def temp_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / 'model.json'
    path.write_text(json.dumps({'schema': 1, 'weights': DEFAULT, 'source': source_files()}))
    monkeypatch.setenv('CATAN_PARAMETER_MODEL', str(path))


def _direct_root(tmp_path):
    """A tiny T13-shaped root: same producer, point, stride and split layout as value-data-t13.json."""
    decl = {'name': 'value-data-tiny', 'producer': 'scripts/direct_shards.py', 'policy': 'planner_offer_accept',
            'max_turns': 1000, 'point': 'end_turn', 'stride': 3, 'shard_games': 2,
            'split': {'train': [170, 4], 'test': [174, 2]}}
    path = tmp_path / 'value-data-tiny.json'
    path.write_text(json.dumps(decl))
    out = tmp_path / 'value-data-tiny-shards'
    direct_shards.main(['--config', str(path), '--output', str(out), '--workers', '1'])
    return decl, {'shards': str(out), 'declaration': str(path)}


def _cfg(root):
    cfg = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    cfg['roots'] = {'t13': root}
    cfg['selection'] = ['t13']
    cfg['common'] = dict(cfg['common'], validation_games=1)
    cfg['arms'] = {'t12s': dict(cfg['arms']['t12s'], data=['t13'])}
    return cfg


def test_t13_declaration_is_its_own_shard_declaration():
    """The real T13 DONE.json config is build_effective_config(declaration): equal on every key check_roots binds."""
    t13 = json.loads((ROOT / 'experiments' / 'value-data-t13.json').read_text())
    made = direct_shards.build_effective_config(t13)
    assert made == t13
    assert all(made.get(k) == t13.get(k) for k in train_value_v2.DATA_KEYS)
    t12 = json.loads((ROOT / 'experiments' / 'value-t12.json').read_text())
    assert t12['roots']['t13']['declaration'] == 'value-data-t13.json'


def test_check_roots_and_loader_accept_a_direct_shards_root(tmp_path, temp_checkpoint):
    decl, root = _direct_root(tmp_path)
    cfg = _cfg(root)
    common, spec = va.arm_spec(cfg, 't12s')
    roots = va.check_roots(cfg, '/', spec['data'])
    path, split = roots['t13']
    assert split == decl['split'] and json.loads((path / 'DONE.json').read_text())['config']['split'] == decl['split']
    (x, y, phase, weight, val, select), ident = va.load(cfg, spec, roots, None, common['seed'])
    assert len(y) == train_value_v2.shard_rows(path, 'train') > 0
    lo, n = decl['split']['train']
    assert select.all() and val.any() and not val.all()
    assert ident['t13'] == va.root_identity(path)
    va.check_training(cfg, 't12s', {'train': ident}, '/')  # what the gate re-checks against the disk
    # the gate's read: the test split's rows lie inside the declared test block and carry a sidecar identity
    test = train_value_v2.shards(path, 'test')
    tlo, tn = split['test']
    assert tlo <= test['game'].min() and test['game'].max() < tlo + tn and len(test['identity']) == 64
    assert not set(test['game'].tolist()) & set(range(lo, lo + n))


def test_check_roots_refuses_a_direct_root_whose_split_differs_from_its_declaration(tmp_path, temp_checkpoint):
    decl, root = _direct_root(tmp_path)
    other = tmp_path / 'value-data-other.json'
    other.write_text(json.dumps({**decl, 'split': {'train': [170, 3], 'test': [173, 3]}}))
    cfg = _cfg({**root, 'declaration': str(other)})
    with pytest.raises(ValueError, match=r"not made under .*differs on \['split'\]"):
        va.check_roots(cfg, '/', ['t13'])
