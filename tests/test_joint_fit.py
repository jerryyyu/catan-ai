import random

import pytest

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip('torch')

from catan_ai.engine import Game  # noqa: E402
from catan_ai.observation import Observation  # noqa: E402
from scripts.joint_cache import pack, unpack  # noqa: E402
from scripts.joint_fit import select, tensors  # noqa: E402
from scripts.joint_inputs import joint_inputs  # noqa: E402
from scripts.joint_model import collate_joint  # noqa: E402


def test_packed_batch_matches_native_masks_and_targets():
    game = Game.new(list('abcd'), 172)
    obs = Observation.from_game(game, game.current)
    rows = [(joint_inputs(obs), dict(value=2, policy=3, belief=[[0, 1, 2, 3, 4]]*3)),
            (joint_inputs(obs, candidates=[]), dict(placement_value=1))]
    data = unpack(pack(rows))
    cfg = dict(uniform_value_rows=0, samples_per_route=[0, 1, 0, 0, 0], placement_afterstates=1)
    assert select(data, cfg, random.Random(172)) == [0, 1]
    flat = [(data['graph'][i], data['history'][i], data['actions'][slice(*data['offsets'][i:i+2])],
             data['labels'][i], data['belief'][i]) for i in range(2)]
    x, y = tensors(flat, 'cpu')
    raw, labels = collate_joint(rows)
    for name, tensor in zip(('graph', 'history', 'actions', 'legal_mask'), x, strict=True):
        assert torch.equal(raw[name], tensor)
    for k in y:
        assert torch.equal(y[k], labels[k])


def test_seal_and_game_split(tmp_path):
    from contextlib import ExitStack
    import json
    from zipfile import ZipFile
    from scripts.joint_fit import inventory, sha256

    folder = tmp_path / 't13-0'
    folder.mkdir()
    path = folder / 'games.zip'
    with ZipFile(path, 'w') as archive:
        for seed in (18, 19):
            archive.writestr(str(seed), 'data')
    cfg = dict(inputs=['t13-0'], dev_modulus=20, dev_residue=19, cache_revision='head',
               source_sha256={'t13-0': 'input'})
    data = dict(schema='joint-cache-v1', split='train', source='t13', index=0, backend='cython',
                outcomes=[dict(seed=18), dict(seed=19)], archive_sha256=sha256(path),
                revision=dict(head='head', dirty=False), input_sha256='input')
    seal = folder / 'DONE.json'
    seal.write_text(json.dumps(data))
    with ExitStack() as stack:
        _, _, roles = inventory(tmp_path, cfg, stack)
        assert roles == dict(train=[('t13-0', 18)], dev=[('t13-0', 19)])
        for change in [dict(split='test'), dict(input_sha256='changed'), dict(outcomes=[])]:
            seal.write_text(json.dumps(dict(data, **change)))
            with pytest.raises(ValueError):
                inventory(tmp_path, cfg, stack)
        seal.write_text(json.dumps(data))
        path.write_bytes(b'changed')
        with pytest.raises(ValueError):
            inventory(tmp_path, cfg, stack)
