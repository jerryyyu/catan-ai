from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip('torch')
from scripts import joint_plan_audit as audit  # noqa: E402
from scripts import joint_plan_panel as p  # noqa: E402


def fork():
    return dict(seat=0, turn=45, moves=['end_turn', 'buy_development', 'end_turn'],
                groups=[0, 1, 0], unique=2,
                outcomes={a: dict(turns=70, winner=int(a != 'native')) for a in p.ARMS})


def test_first_move_agreement_can_have_distinct_suffixes():
    row = fork()
    row['outcomes']['zero']['turns'] += 1
    with pytest.raises(ValueError, match='reused outcome'):
        audit.check_fork(row)
    row['unique'] = 3
    audit.check_fork(row)
    row['groups'] = [0, 2, 0]
    with pytest.raises(ValueError, match='first moves'):
        audit.check_fork(row)


def test_paired_board_denominator_and_seals(tmp_path, monkeypatch):
    def write(name, data):
        raw = json.dumps(data).encode()
        (tmp_path/name).write_bytes(raw)
        return sha256(raw).hexdigest()

    flags = dict.fromkeys(['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                           'MKL_NUM_THREADS', 'CATAN_TILES_ACCEL'], '1')
    binaries = dict.fromkeys(['engine_binary', 'scoring_binary', 'tiles_binary'], 'a'*64)
    binaries['engine_backend'] = sha256(b'cython').hexdigest()
    start = dict(flags=dict(flags, PYTHONHASHSEED='0'), parameters='b'*64, binaries=binaries,
                 design=p.DESIGN, declaration_sha256=p.declaration(), power=p.check_design(p.DESIGN),
                 release=list(p.RELEASES[p.PRIMARY]), polish_meta=p.META, polish=p.WEIGHTS,
                 source=dict(head=audit.PRODUCER, dirty=False), workers=8, backend='cython')
    pin = write('start.json', start)
    rows = [dict(seed=15700000+i, turns=80, winner=2, precision=p.PRECISION, seconds=1.,
                 forks=[fork() if i < 128 else None, None, None, None]) for i in range(1024)]
    files = {name: write(name, row) for row in rows for name in [f"{row['seed']}.json"]}
    done = dict(start, result=p.summary(rows), files=files, seconds=50.)
    seal = write('DONE.json', done)
    report = audit.audit(tmp_path, pin, seal)
    assert report['no_fork_seats'] == 3968 and report['boards_with_forks'] == 128
    assert "handoff" in report["eligibility"]
    with pytest.raises(ValueError, match="runtime"):
        audit.check_manifest(dict(start, source=dict(head="c1128b3f13851e6b022859bc053603d8cb63b320", dirty=False)))
    assert report['discordant']['native-t12s']['only_a'] == 128
    assert report['result']['tests']['native-t12s']['lift'] == 128/4096
    with pytest.raises(ValueError, match='runtime'):
        audit.check_manifest(dict(start, workers=24))
    bad = deepcopy(done)
    bad['result']['tests']['native-t12s']['lift'] = 1.
    forged = write('DONE.json', bad)
    with pytest.raises(ValueError, match='digest'):
        audit.audit(tmp_path, pin, seal)
    with pytest.raises(ValueError, match='summary'):
        audit.audit(tmp_path, pin, forged)
    monkeypatch.setattr(p, 'summary', lambda rows: bad['result'])
    with pytest.raises(ValueError, match='independent'):
        audit.audit(tmp_path, pin, forged)
    write('15700001.json', rows[0])
    with pytest.raises(ValueError, match='digest'):
        audit.audit(tmp_path, pin, forged)
