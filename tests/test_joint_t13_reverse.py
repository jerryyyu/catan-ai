from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_t13_reverse as rev, joint_t13_import as imp  # noqa: E402


def test_t13_reverse_no_gap_or_holdout():
    proof = dict(script=rev.sha256(Path(rev.__file__)), revision=rev.REV, source=rev.SEAL,
                 workers=5, parity=list(rev.PARITY), shards={'75': {}, '74': {}})
    assert imp.prefix(proof, 74) == (75, 74)
    with pytest.raises(ValueError):
        imp.prefix(proof, 76)
    del proof['shards']['75']
    with pytest.raises(ValueError):
        imp.prefix(proof, 74)


def test_exclude_truncations_and_check_winner():
    seeds = list(range(4875000, 4880000))
    m = dict(split='train', seeds=[seeds[0], seeds[-1]],
             outcomes={str(s):dict(winner=0, truncated=s==seeds[-1]) for s in seeds})
    c = dict(source='t13', index=75, split='train', schema='joint-cache-v1', revision=rev.REV,
             workers=5, board_cache=True, backend='cython', input_sha256=rev.SEAL,
             truncated_seeds=seeds[-1:], outcomes=[dict(seed=s, winner=0) for s in seeds[:-1]])
    assert rev.validate(75,m,c)==seeds[:-1]
    for bad in (dict(c,truncated_seeds=[]),dict(c,split='test'),dict(c,board_cache=False)):
        with pytest.raises(ValueError):
            rev.validate(75,m,bad)
    c['outcomes'][0]['winner']=1
    with pytest.raises(ValueError):
        rev.validate(75,m,c)
