import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_portable as port  # noqa: E402


def test_stream_to_inventory_and_repeat(tmp_path, monkeypatch):
    def save(path, data):
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))
        return port.sha256(path)

    monkeypatch.setattr(port, 'INDICES', range(300, 301))
    hashes, games = {}, []
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode='w:gz') as stream:
        for seed in range(3530000, 3530100):
            body = json.dumps(dict(seed=seed, winner=0 if seed>3530000 else None,
                                   truncated_game=seed==3530000)).encode()
            member = tarfile.TarInfo(f'{seed}.json')
            member.size = len(body)
            stream.addfile(member, io.BytesIO(body))
            hashes[str(seed)] = hashlib.sha256(body).hexdigest()
            if seed>3530000:
                games.append(dict(seed=seed, winner=0))
    side = save(tmp_path/'train-0006.json', dict(source_sha256=hashes))
    monkeypatch.setattr(port, 'recipe', lambda _: {'t10': {6:side}})
    rev = dict(head=port.HEAD, dirty=False)
    path = tmp_path/'t10-300'
    path.mkdir()
    with ZipFile(path/'games.zip', 'x') as z:
        for game in games:
            z.writestr(str(game['seed']), b'fixture')
    seal = save(path/'DONE.json', dict(schema='joint-cache-v1', revision=rev, backend='cython',
                index=300, source='t10', split='train', reconstructed=True, input_sha256=side,
                truncated_seeds=[3530000], outcomes=games, archive_sha256=port.sha256(path/'games.zip')))
    proof = save(tmp_path/'verified.json', dict(revision=rev, backend='cython', script=port.SCRIPT,
                 probe=port.PROBE, shards=[dict(index=300, seal=seal, eligible=99, truncated=1)]))
    save(tmp_path/'base/inventory.json', dict(inputs=[], dev_modulus=20, dev_residue=19,
         shard_revisions={}, seal_sha256={}, seed_sha256={}, source_sha256={}))

    def stage(parent, name, payload):
        monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(payload)))
        port.run(tmp_path/parent, port.sha256(tmp_path/parent/'inventory.json'),
                 tmp_path, proof, tmp_path, tmp_path/name)
        return json.loads((tmp_path/name/'portable.json').read_bytes())

    assert stage('base','first',raw.getvalue())['additions']=={'train':94,'dev':5}
    result = stage('first','second',raw.getvalue())
    assert result['duplicates']==['t10-300'] and sum(result['additions'].values())==0
    with pytest.raises((ValueError,tarfile.ReadError)):
        stage('base','bad',raw.getvalue()[:100])
    assert not (tmp_path/'bad/inventory.json').exists()


def test_rejects_duplicate_with_different_payload(tmp_path):
    for name in ('first.zip','games.zip'):
        with ZipFile(tmp_path/name,'x') as z:
            z.writestr('3530000',name)
    seal = dict(input_sha256='abc',outcomes=[dict(seed=3530000,winner=1)],truncated_seeds=[])
    with pytest.raises(ValueError,match='payloads'):
        port.overlap(dict(seal,path=tmp_path/'first.zip'),tmp_path,seal)
