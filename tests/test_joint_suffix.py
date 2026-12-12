import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_suffix as suffix  # noqa: E402


def test_unhealthy_attempts_move_boundary_and_never_add_test_shard():
    shards = [dict(shard=i, attempts=4, completed=c) for i, c in enumerate((3, 3, 3, 4, 4))]
    assert suffix.ranges(shards, limit=10, size=4) == {2: (6, 3), 3: (9, 1)}
    with pytest.raises(ValueError):
        suffix.ranges(shards[:3], limit=10, size=4)
    with pytest.raises(ValueError):
        suffix.ranges(shards[::-1], limit=10, size=4)


def test_end_to_end_training_suffix(tmp_path, monkeypatch):
    def save(name, data):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return suffix.sha256(path)

    cfg = dict(seeds=[11600000, 408000])
    config_pin = save('ready.json', cfg)
    monkeypatch.setattr(suffix, 'CONTINUATION_SHA', config_pin)
    identity = dict(source=dict(head=suffix.CONTINUATION_HEAD, dirty=False), engine_backend='cython')
    rev = dict(head=suffix.TAIL, dirty=False)
    size = 2048
    shards = [dict(shard=i, attempts=size, completed=size, receipt_sha256=str(i),
                   data_sha256=str(i)) for i in range(196)]
    start = 185*size
    used = 380000-start
    games = [dict(seed=11600000+start+i, exported=True, healthy=True, winner_position=0, rejected=[0]*4,
                  truncated=False, crash=None, native_fallbacks=int(i == used-1)) for i in range(size)]
    receipt = save('shards/shard-00185.receipt.json', dict(config=cfg, config_sha256=config_pin,
                   shard=185, data_sha256='185', games=games, **identity))
    shards[185]['receipt_sha256'] = receipt
    corpus = save('corpus/DONE.json', dict(config=cfg, config_sha256=config_pin, identity=identity,
                  shards=shards, completed=size*196, selected=400000, split={'train':[0,380000],'test':[380000,20000]}))
    snapshot = save('base/inventory.json', dict(inputs=[], dev_modulus=20, dev_residue=19,
                    shard_revisions={}, seed_sha256={}, seal_sha256={}, source_sha256={}))
    path = tmp_path/'tail1/greedy-185/games.zip'
    path.parent.mkdir(parents=True)
    with ZipFile(path, 'x') as z:
        for g in games[:used-1]:
            z.writestr(str(g['seed']), b'fixture')
    boundary = dict(start=start, count=used, train_limit=380000, config_sha256=config_pin,
                    receipt_sha256=[s['receipt_sha256'] for s in shards[:186]])
    seal = dict(schema='joint-cache-v1', source='greedy', index=185, split='train', backend='cython',
                input_sha256=receipt, archive_sha256=suffix.sha256(path), revision=rev,
                train_boundary=boundary, static_reconstruction=True, board_cache=True,
                outcomes=[dict(seed=g['seed'], winner='greedy-seat-0') for g in games[:used-1]])

    def stage(out):
        digest = save('tail1/greedy-185/DONE.json', seal)
        tail = save('tail1/verified.json', dict(revision=rev, script=suffix.SCRIPT, config=config_pin,
                    corpus=corpus, shards={'185':dict(start=start, used=used, eligible=used-1, sha256=digest)}))
        suffix.run(tmp_path/'base', snapshot, tmp_path, corpus, tail, tmp_path/out)

    stage('first')
    inv = json.loads((tmp_path/'first/inventory.json').read_bytes())
    seeds = [g['seed'] for g in games[:used-1]]
    assert inv['seed_sha256']=={'greedy-185':hashlib.sha256(json.dumps(seeds, separators=(',', ':')).encode()).hexdigest()}
    assert sum(json.loads((tmp_path/'first/suffix.json').read_bytes())['additions'].values()) == used-1
    boundary['receipt_sha256'][0] = 'wrong'
    with pytest.raises(ValueError, match='boundary'):
        stage('changed')
    boundary['receipt_sha256'][0] = '0'
    seal['outcomes'][-1]['seed'] = games[used]['seed']
    with pytest.raises(ValueError, match='labels'):
        stage('leak')
