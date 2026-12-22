"""Before a native-recorder batch: play the declaration's smoke shard with the plain and the native recorder on this host.

Every decoded output must be equal (value rows, search rows, search log, replays and game records apart from timings).
Writes ``<out>/PASS.json`` with both speeds and exits 0; any difference, or too little free disk, exits non-zero and the
launcher (``launch_gen500k.sh``) then never starts the batch. A PASS for the same commit, declaration and host is reused, so
resuming a paused batch does not repeat the check.

    python scripts/recorder_check.py --config experiments/value-data-r22-500k.json --host ultra --workers 28 --out DIR
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import onpolicy_rows as op  # noqa: E402

TIMINGS = ('play_s', 'rows_s', 'total_s')


def plain_declaration(raw):
    """The same declaration on the plain recorder."""
    return {**{k: v for k, v in raw.items() if not k.startswith('record_rows')}, 'producer': op.PRODUCER}


def outputs(out):
    """({name: sha256 of the decoded content}, DONE.json) of a sealed root; timings and the parity sample are left out."""
    done, found = op.check_seal(out), {}
    for stem in sorted(done['shards']):
        for kind, path in op.shard_paths(Path(out) / stem, op.SHARD_FILES + op.SEARCH_FILES).items():
            if kind.endswith('npz'):
                with zipfile.ZipFile(path) as archive:
                    for name in archive.namelist():
                        with archive.open(name) as stream:
                            found[f'{stem}/{kind}/{name}'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            elif kind in ('replays.jsonl.gz', 'search.jsonl.gz'):
                with gzip.open(path) as stream:
                    found[f'{stem}/{kind}'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            elif kind == 'games.jsonl.gz':
                with gzip.open(path, 'rt') as stream:
                    rows = [json.loads(line) for line in stream]
                rows = [{k: v for k, v in r.items() if k not in (*TIMINGS, 'stock_parity')} for r in rows]
                found[f'{stem}/{kind}'] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return found, done


def compare(plain, native):
    (a, x), (b, y) = outputs(plain), outputs(native)
    differ = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    games = x['counts']['games']
    speed = {k: round(3600 * games / d['elapsed_s']) for k, d in (('plain', x), ('native', y))}
    return {'games': games, 'outputs_compared': len(a), 'differ': differ, 'counts': [x['counts'], y['counts']],
            'games_per_hour': speed, 'native_speedup': round(x['elapsed_s'] / y['elapsed_s'], 3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--config', type=Path, required=True)
    ap.add_argument('--host', required=True)
    ap.add_argument('--workers', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    raw = json.loads(args.config.read_text())
    if 'record_rows' not in raw:
        print('plain recorder: nothing to compare')
        return 0
    free = shutil.disk_usage(ROOT).free / 2 ** 30
    if free < raw.get('min_free_gib', 0):
        print(f'refused: {free:.0f} GiB free, the declaration asks for {raw["min_free_gib"]}', file=sys.stderr)
        return 2
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    ident = {'head': head, 'config_sha256': op.file_sha(args.config), 'hostname': platform.node(), 'workers': args.workers}
    passed = args.out / 'PASS.json'
    if passed.exists() and {k: json.loads(passed.read_text()).get(k) for k in ident} == ident:
        print(f'recorder check already passed here: {passed}')
        return 0
    run = args.out / time.strftime('%Y%m%dT%H%M%S')
    run.mkdir(parents=True)
    (run / 'plain.json').write_text(json.dumps(plain_declaration(raw)))
    (run / 'native.json').write_text(json.dumps(raw))
    seat = next(k for k, v in raw['seat_options'].items() if v == raw['selected_seat'])
    for arm in ('plain', 'native'):
        cmd = [sys.executable, 'scripts/onpolicy_rows.py', '--config', str((run / f'{arm}.json').resolve()), '--smoke-seat',
               seat, '--host', args.host, '--out', str((run / arm).resolve()), '--workers', str(args.workers)]
        rc = subprocess.run(cmd, cwd=ROOT, env=os.environ).returncode
        if rc:
            print(f'refused: the {arm} recorder run ended with rc {rc}', file=sys.stderr)
            return 2
    result = {**ident, **compare(run / 'plain', run / 'native'), 'run': run.name}
    op.publish_json(run / 'result.json', result)
    print(json.dumps(result, indent=1))
    if result['differ'] or any(c['unhealthy'] or c['truncated'] for c in result['counts']):
        print('refused: the recorders differ on this host, or a game was unhealthy', file=sys.stderr)
        return 3
    passed.unlink(missing_ok=True)
    op.publish_json(passed, result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
