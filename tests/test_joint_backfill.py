import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.joint_backfill import INDEX, REV, SIZE, WORKERS, eligible, sha256, verify  # noqa: E402


def test_backfill_omits_heldout_boundary_and_native_fallbacks():
    assert len(set(INDEX)) == len(INDEX) == 100
    assert max(INDEX) == 184 and set(INDEX).isdisjoint(range(120, 145))
    cfg = dict(seeds=[11600000, 408000], selection=dict(train_completed_games=380000))
    for i in (60, 184, 185):
        first = cfg['seeds'][0]+SIZE*i
        games = [dict(seed=first+j, exported=j < 2, native_fallbacks=int(j == 1), winner_position=2)
                 for j in range(SIZE)]
        meta = dict(shard=i, completed=2, attempts=SIZE, data_sha256='data')
        receipt = dict(shard=i, config=cfg, games=games, data_sha256='data')
        if i in INDEX:
            assert eligible(i, cfg, meta, receipt) == [(first, 'greedy-seat-2')]
            games.reverse()
        with pytest.raises(ValueError):
            eligible(i, cfg, meta, receipt)


def test_archive_must_match_outcome_order_and_pin(tmp_path):
    archive = tmp_path/'games.zip'
    with ZipFile(archive, 'x') as z:
        z.writestr('2', b'bytes')
    seal = dict(revision=REV, workers=WORKERS, backend='cython', split='train', index=60,
                source='greedy', input_sha256='receipt', archive_sha256=sha256(archive),
                outcomes=[dict(seed=2, winner='winner')], static_reconstruction=True,
                board_cache=True, truncated_seeds=[])
    (tmp_path/'DONE.json').write_text(json.dumps(seal))
    assert verify(tmp_path, 60, [(2, 'winner')], 'receipt')['count'] == 1
    with pytest.raises(ValueError):
        verify(tmp_path, 60, [(2, 'other')], 'receipt')
    archive.write_bytes(b'changed')
    with pytest.raises(ValueError):
        verify(tmp_path, 60, [(2, 'winner')], 'receipt')
