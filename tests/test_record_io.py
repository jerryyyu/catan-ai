"""Raw game records read the same as ``<seed>.json`` or gzip ``<seed>.json.gz`` (identity = decompressed bytes)."""
import gzip
import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import compress_records  # noqa: E402
from record_io import find_record, read_record_bytes, record_paths, record_sha256, seed_of  # noqa: E402

POLICY, SEED = 'planner_offer_accept', 2650000


def _root(tmp_path, seeds=(10, 11, 12)):
    root = tmp_path / 'runs' / 'src'
    (root / 'games').mkdir(parents=True)
    (root / 'manifest.json').write_text(json.dumps({'identity_sha256': 'idx', 'config': {'policy': POLICY}}))
    (root / 'config.json').write_text('{"seeds": [10, 3]}\n')
    for s in seeds:
        (root / 'games' / f'{s}.json').write_text(json.dumps({'seed': s, 'identity': 'idx', 'rows': list(range(s))}))
    return root


def test_compress_in_place_keeps_identities_and_is_idempotent(tmp_path):
    root = _root(tmp_path)
    before = {s: record_sha256(p) for s, p in record_paths(root / 'games').items()}
    raw = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in record_paths(root / 'games').items()}
    assert before == raw and sorted(before) == [10, 11, 12]
    summary = compress_records.main(['--root', str(root), '--workers', '2'])
    assert summary['files'] == 3 and summary['verified'] and summary['skipped'] == 0
    paths = record_paths(root / 'games')
    assert all(p.name.endswith('.json.gz') for p in paths.values()) and not list((root / 'games').glob('*.json'))
    assert {s: record_sha256(p) for s, p in paths.items()} == before
    assert [seed_of(p) for p in paths.values()] == [10, 11, 12]
    assert gzip.decompress(paths[10].read_bytes()) == read_record_bytes(paths[10])
    listing = (root / 'games' / 'RECORDS.sha256').read_text().split('\n')
    assert listing[0].split()[:2] == ['10', before[10]]
    packed = {s: p.read_bytes() for s, p in paths.items()}
    again = compress_records.run(root)
    assert again['skipped'] == 3 and {s: p.read_bytes() for s, p in record_paths(root / 'games').items()} == packed
    # an interrupted run (both forms present) is finished by verifying the .gz and removing the raw file
    (root / 'games' / '10.json').write_bytes(read_record_bytes(paths[10]))
    with pytest.raises(ValueError, match='stored twice'):
        record_paths(root / 'games')
    with pytest.raises(ValueError, match='stored twice'):
        find_record(root / 'games', 10)
    compress_records.run(root)
    assert record_paths(root / 'games')[10].name == '10.json.gz'
    # a raw file that disagrees with the listing is refused
    (root / 'games' / '10.json').write_text('{"seed": 10}')
    with pytest.raises(ValueError):
        compress_records.run(root)


def test_gzip_output_is_reproducible(tmp_path):
    a, b = _root(tmp_path / 'a'), _root(tmp_path / 'b')
    compress_records.run(a)
    compress_records.run(b)
    assert (a / 'games' / '11.json.gz').read_bytes() == (b / 'games' / '11.json.gz').read_bytes()


def test_compress_to_dest_copies_root_and_removes_source_only_on_request(tmp_path):
    root = _root(tmp_path)
    (root / 'extra').mkdir()
    (root / 'extra' / 'log.txt').write_text('x')
    before = {s: record_sha256(p) for s, p in record_paths(root / 'games').items()}
    manifest = (root / 'manifest.json').read_bytes()
    ssd = tmp_path / 'ssd'
    summary = compress_records.main(['--root', str(root), '--dest', str(ssd)])
    out = ssd / 'src'
    assert summary['dest'] == str(out.resolve()) and summary['verified_files'] == 6 and not summary['source_removed']
    assert (out / 'manifest.json').read_bytes() == manifest
    assert (out / 'config.json').read_bytes() == (root / 'config.json').read_bytes()
    assert (out / 'extra' / 'log.txt').read_text() == 'x'
    assert {s: record_sha256(p) for s, p in record_paths(out / 'games').items()} == before
    assert sorted(p.name for p in (root / 'games').iterdir()) == ['10.json', '11.json', '12.json']  # untouched
    summary = compress_records.main(['--root', str(root), '--dest', str(ssd), '--remove-source'])
    assert summary['source_removed'] and summary['skipped'] == 3 and not root.exists()
    assert {s: record_sha256(p) for s, p in record_paths(out / 'games').items()} == before


def test_refusals(tmp_path):
    root = _root(tmp_path)
    (root / 'manifest.json').unlink()
    with pytest.raises(ValueError, match='manifest.json'):
        compress_records.run(root)
    root = _root(tmp_path / 'b')
    with pytest.raises(ValueError, match='overlaps'):
        compress_records.run(root, dest=root.parent)
    with pytest.raises(ValueError, match='--dest'):
        compress_records.run(root, remove_source=True)
    (root / 'games' / '10.json.gz').write_bytes(gzip.compress((root / 'games' / '10.json').read_bytes()))
    with pytest.raises(ValueError, match='stored twice'):
        compress_records.run(root, dest=tmp_path / 'ssd')
    with pytest.raises(ValueError):
        seed_of(root / 'games' / 'RECORDS.sha256')


# --------------------------------------------------------- real readers on a real record
@pytest.fixture(scope='module')
def real_record(tmp_path_factory):
    """One planner_offer_accept game record as ``rank_data.run_game`` writes it, plus its gzip twin."""
    pytest.importorskip('numpy')
    rank = runpy.run_path(str(ROOT / 'scripts' / 'rank_data.py'))
    base = tmp_path_factory.mktemp('rec')
    raw = base / 'raw' / 'games' / f'{SEED}.json'
    raw.parent.mkdir(parents=True)
    cfg = {'policy': POLICY, 'max_turns': 1000, 'seeds': [SEED, 1], 'decision_rate': 0.}
    rank['run_game']((SEED, cfg, str(raw), 'idx'))
    (base / 'raw' / 'manifest.json').write_text(json.dumps({'identity_sha256': 'idx', 'config': cfg}))
    packed = base / 'gz'
    summary = compress_records.run(base / 'raw', dest=packed)
    assert summary['files'] == 1
    return raw, packed / 'raw' / 'games' / f'{SEED}.json.gz'


def test_reencode_replay_reads_gzip_with_the_raw_identity(real_record):
    import numpy as np
    import reencode_v2
    raw, packed = real_record
    a = reencode_v2.replay((SEED, str(raw), 'idx', 'roll', 4, 1000, POLICY))
    b = reencode_v2.replay((SEED, str(packed), 'idx', 'roll', 4, 1000, POLICY))
    assert a[4] == b[4] == hashlib.sha256(raw.read_bytes()).hexdigest() == record_sha256(packed)
    assert a[0] == b[0] and a[3] == b[3] and a[5] == b[5] and len(a[1]) == len(b[1]) > 0
    assert all(np.array_equal(x, y) for x, y in zip(a[1], b[1])) and list(a[2]) == list(b[2])


def test_setup_rows_reads_gzip(real_record):
    import numpy as np
    import setup_data
    raw, packed = real_record
    rows_a, trunc_a, sha_a = setup_data.setup_rows(SEED, str(raw), 'idx', POLICY, 1000)
    rows_b, trunc_b, sha_b = setup_data.setup_rows(SEED, str(packed), 'idx', POLICY, 1000)
    assert sha_a == sha_b == record_sha256(raw) and trunc_a == trunc_b
    assert len(rows_a) == len(rows_b) > 0
    assert all(np.array_equal(x[0], y[0]) and x[1:] == y[1:] for x, y in zip(rows_a, rows_b))


def test_endnow_job_reads_gzip(real_record, monkeypatch):
    import endnow_data
    raw, packed = real_record
    winner = json.loads(raw.read_bytes())['winner']
    seen = []

    def play(seed, policy, max_turns, source_winner):  # the fork itself is covered by test_value_arms
        seen.append(source_winner)
        return ([1.0], 1, (5, 0, 0.0, 0.0)), False, 1
    monkeypatch.setattr(endnow_data, 'play', play)
    a = endnow_data.job((SEED, str(raw), 'idx', POLICY, 1000))
    b = endnow_data.job((SEED, str(packed), 'idx', POLICY, 1000))
    assert a == b and a[4] == record_sha256(packed) and seen == [winner, winner]
    with pytest.raises(ValueError, match='declared root'):
        endnow_data.job((SEED + 1, str(packed), 'idx', POLICY, 1000))


def test_discovery_in_data_mains_accepts_gzip(real_record, tmp_path):
    """``reencode_v2.main`` style discovery: record_paths over a mixed root resolves each seed once."""
    raw, packed = real_record
    games = tmp_path / 'games'
    games.mkdir()
    (games / packed.name).write_bytes(packed.read_bytes())
    (games / '7.json').write_text('{}')
    assert record_paths(games) == {SEED: games / packed.name, 7: games / '7.json'}
