import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_backfill_import as imp  # noqa: E402


def test_reverse_progress_must_be_contiguous():
    proof = dict(script=imp.SCRIPT, probe=imp.PROBE, revision=imp.REV, workers=12, corpus='pin',
                 shards={str(i): {} for i in imp.ORDER[:41]})
    assert imp.prefix(proof, 119, 'pin')[-2:] == (145, 119)
    for last in (185, 120, 118):
        with pytest.raises(ValueError):
            imp.prefix(proof, last, 'pin')
    del proof['shards']['173']
    with pytest.raises(ValueError):
        imp.prefix(proof, 119, 'pin')


def test_reconcile_payloads_and_filter_fallback_before_publish(tmp_path, monkeypatch):
    def save(name, value):
        path = tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return imp.sha256(path)

    base = save('base/inventory.json', dict(inputs=[], dev_modulus=20, dev_residue=19,
                source_sha256={}, seed_sha256={}, seal_sha256={}, shard_revisions={}))
    config = dict(seeds=[11600000, 408000], shard_games=2048, selection=dict(train_completed_games=380000))
    pin = save('ready.json', config)
    monkeypatch.setattr(imp, 'CONTINUATION_SHA', pin)
    identity = dict(source=dict(head=imp.CONTINUATION_HEAD, dirty=False), engine_backend='cython',
                    comparator={}, openhex={})
    shards = [dict(shard=i, completed=2048, attempts=2048, data_sha256=str(i)) for i in range(196)]
    first = 11600000+184*2048
    games = [dict(seed=first+i, exported=True, native_fallbacks=int(i==0), healthy=True,
                  truncated=False, crash=None, rejected=[0]*4, winner_position=1) for i in range(2048)]
    receipt = save('shards/shard-00184.receipt.json', dict(**identity, config=config, config_sha256=pin,
                   shard=184, games=games, data_sha256='184'))
    shards[184]['receipt_sha256'] = receipt
    corpus = save('corpus/DONE.json', dict(config=config, config_sha256=pin, identity=identity,
                  shards=shards, completed=2048*196, selected=400000, split=dict(train=[0,380000], test=[380000,20000])))
    name = 'greedy-184'
    folder = tmp_path/'cache1'/name
    folder.mkdir(parents=True)
    def produce(payload):
        with ZipFile(folder/'games.zip', 'w') as z:
            for g in games[1:]:
                z.writestr(str(g['seed']), payload)
        seal = save(folder/'DONE.json', dict(schema='joint-cache-v1', source='greedy', index=184, split='train',
                    input_sha256=receipt, archive_sha256=imp.sha256(folder/'games.zip'), revision=imp.REV,
                    workers=12, static_reconstruction=True, board_cache=True, backend='cython', truncated_seeds=[],
                    outcomes=[dict(seed=g['seed'], winner='greedy-seat-1') for g in games[1:]]))
        return save('cache1/verified-184.json', dict(script=imp.SCRIPT, probe=imp.PROBE, revision=imp.REV,
                    workers=12, corpus=corpus, shards={'184': dict(receipt=receipt, count=2047, seal=seal)}))

    proof = produce(b'packed')
    first_out = tmp_path/'first'
    imp.run(tmp_path/'base', base, tmp_path, corpus, 184, proof, first_out)
    stats = json.loads((first_out/'backfill.json').read_bytes())
    assert sum(stats['additions'].values()) == 2047 and stats['additions']['dev'] > 0
    # Keep an independent local copy so changing Ultra cannot change the prior snapshot.
    import shutil
    (first_out/name).unlink()
    shutil.copytree(folder, first_out/name)
    snapshot = imp.sha256(first_out/'inventory.json')
    imp.run(first_out, snapshot, tmp_path, corpus, 184, proof, tmp_path/'repeat')
    report = json.loads((tmp_path/'repeat/backfill.json').read_bytes())
    assert report['duplicates'] == [name] and sum(report['additions'].values()) == 0
    assert imp.sha256(tmp_path/'repeat/inventory.json') == snapshot
    with pytest.raises(ValueError, match='different duplicate payloads'):
        imp.run(first_out, snapshot, tmp_path, corpus, 184, produce(b'changed'), tmp_path/'bad')
    assert not (tmp_path/'bad/inventory.json').exists()
