"""Run this file externally with the pinned #224 Cython producer on Ultra."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
from zipfile import ZipFile

from scripts.artifact_guard import publish, sha256
from scripts.joint_cache import BACKEND, build, fold, records, source_revision

REV = dict(head='b80ebe101c7890caf448fc1f3143244033f3ddb9', dirty=False)
SEAL = 'bbed2a2f5146c31ad2e3e3852102d362af9c8f769c3e0e50ba31b86fd2d8f5ea'
ORDER = tuple(range(75, 47, -1))
WORKERS = 5
PARITY = (
    '55b770a612d03171824a739f45e3b2a957de447217b196ba058d01c55432d00b',
    '95fac2e3a4370b1634faecf7e5aa008827024317df36c6696cc9688ed9e0a58f',
    '4a56834bf7f2162a16264d92a49c01c1d7ebf06cb2b17ee7f6b233e8b369ae92',
)


def validate(i, meta, cache):
    if i not in ORDER:
        raise ValueError('outside T13 training selection')
    start = 4500000 + i*5000
    seeds = list(range(start, start+5000))
    if (meta['split'] != 'train' or meta['seeds'] != [start, seeds[-1]]
            or sorted(map(int, meta['outcomes'])) != seeds):
        raise ValueError('unexpected T13 source')
    outcomes = meta['outcomes']
    expected = [(s, outcomes[str(s)]['winner']) for s in seeds if not outcomes[str(s)]['truncated']]
    if (cache['source'] != 't13' or cache['index'] != i or cache['split'] != 'train'
            or cache['schema'] != 'joint-cache-v1' or cache['revision'] != REV
            or cache['workers'] != WORKERS or not cache['board_cache'] or cache['backend'] != 'cython'
            or cache['input_sha256'] != SEAL or any(w not in range(4) for s,w in expected)
            or cache['truncated_seeds'] != [s for s in seeds if outcomes[str(s)]['truncated']]
            or [(g['seed'], g['winner']) for g in cache['outcomes']] != expected):
        raise ValueError('cache or outcome mismatch')
    return [s for s, _ in expected]


def run(base, mode):
    root = base/'source'
    script = sha256(Path(__file__))
    if BACKEND != 'cython' or source_revision() != REV or sha256(root/'DONE.json') != SEAL:
        raise ValueError('wrong checkout or T13 seal')
    games = iter(records(root, 'train', 0))
    for i, expected in enumerate(PARITY):
        info, raw = fold(('t13', next(games)), board_cache=True)
        if info['seed'] != 4500000+i or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Mini/Ultra training payload mismatch')
    print('Mini parity', script, flush=True)
    if mode == 'check':
        return
    if mode != 'run':
        raise ValueError('unknown mode')
    out = base/'cache1'
    out.mkdir(exist_ok=False)
    start = time.monotonic()
    shards = {}
    for i in ORDER:
        if shutil.disk_usage(out).free < 40*1024**3 or sha256(Path(__file__)) != script:
            raise ValueError('disk reserve or producer changed')
        folder = out/f't13-{i}'
        build(root, 't13', i, folder, WORKERS, board_cache=True)
        seal = folder/'DONE.json'
        cache = json.loads(seal.read_bytes())
        seeds = validate(i, json.loads((root/f'train-{i:04d}.json').read_bytes()), cache)
        if sha256(folder/'games.zip') != cache['archive_sha256']:
            raise ValueError('archive changed')
        with ZipFile(folder/'games.zip') as z:
            if z.namelist() != list(map(str, seeds)) or z.testzip() is not None:
                raise ValueError('invalid payloads')
        shards[i] = dict(seal=sha256(seal), games=len(seeds))
        report = dict(script=script, source=SEAL, revision=REV, parity=PARITY, workers=WORKERS,
                      elapsed_s=time.monotonic()-start, shards=shards)
        path = out/f'verified-{i}.json'
        publish(path, lambda p, report=report: p.write_text(json.dumps(report)))
        print(i, len(seeds), sha256(path), flush=True)


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2])
