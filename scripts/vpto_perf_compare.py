"""Cross-check a rotated qualification against an independently sealed screen."""
import hashlib
import json
from pathlib import Path
import sys

from scripts.vpto_perf_summary import summary


def compare(directory, reference):
    result = summary(directory / 'run')
    relative = 'run/pairs.jsonl'
    lines = (reference / 'SHA256SUMS').read_text().splitlines()
    expected = [line.split()[0] for line in lines if line.split()[1] == relative]
    raw = (reference / relative).read_bytes()
    # Do not accept an arbitrary self-consistent receipt as the historical baseline.
    pinned = '37ac95134f1e8a9144afe179b97c285968fb31c919d67e55847646cde25a7945'
    if expected != [pinned] or hashlib.sha256(raw).hexdigest() != pinned:
        raise ValueError('reference seal mismatch')
    header, *original, done = map(json.loads, raw.splitlines())
    meta, *current, end = map(json.loads, (directory / relative).read_bytes().splitlines())
    if (meta.get('contrast') != '502-rotation' or meta['field'] != 'screen' or header['field'] != 'screen' or done != end
            or done != {'matched': 32} or len(current) != 32):
        raise ValueError('expected complete eight-board screens')
    actions = 0
    for source, row in zip(original, current, strict=True):
        for key in ('game', 'replay'):
            if not all(a[tag][key] == source['base'][key] for a in (source, row) for tag in ('base', 'fast')):
                raise ValueError('reference divergence')
        actions += row['base']['game']['actions']
    return dict(result, reference=header['head'], reference_sha=expected[0], actions_per_arm=actions)


if __name__ == '__main__':
    print(json.dumps(compare(*map(Path, sys.argv[1:]))))
