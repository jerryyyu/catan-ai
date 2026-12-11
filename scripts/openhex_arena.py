"""Run a declared OpenHex arena config, merge shard receipts, or pair two matchup receipts.

    # every matchup of a config (Cython, the default for new runs):
    uv run --group native --with numpy python scripts/cython_run.py -- uv run --group native --with numpy \\
        python scripts/openhex_arena.py --config experiments/openhex-arena-smoke.json --out runs/openhex-arena-smoke --workers 4
    # one shard of the seed block (seed index % N == K); merge the shards afterwards:
    ... scripts/openhex_arena.py --config C --out runs/X/shard-0 --shard 0/2
    python scripts/openhex_arena.py --merge runs/X/merged runs/X/shard-0 runs/X/shard-1
    # paired analysis of two matchup receipts with identical opponents and seeds:
    python scripts/openhex_arena.py --pair runs/X/candidate.json runs/X/control.json
    # DEV admission only (no game; any status), e.g. under the Cython launcher:
    ... scripts/cython_run.py -- uv run --group native --with numpy python scripts/openhex_arena.py --admit-only C
    # joint verdict of a DEV declaration (every gate: lift, LCB, eligibility, p95 latency, rejected actions):
    python scripts/openhex_arena.py --verdict experiments/openhex-tuned-dev.json runs/openhex-tuned-dev-v1

Writes one receipt per matchup (``<out>/<matchup>.json``) and ``<out>/summary.json``; see
``tools/openhex/arena.py`` for seat specs, rotation, health and the paired analysis. Exit status 1 when
any game is unhealthy (a rejected action, bridge error, crash or failed audit), 2 on a refused pairing, merge,
verdict or DEV admission (``tools.openhex.arena.admit``: pinned artifacts, every seat loads, declared
power), 3 when an output path already exists (checked before any game; every receipt, merge and pairing is
published exclusively through ``scripts/artifact_guard.publish``, so a retry never replaces a completed one).
A config whose ``status`` is not ``ready`` is refused (declarations such as the calibration run).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from tools.openhex.arena import (AdmissionRefused, PairingRefused, admit, load_config, merge, pair,  # noqa: E402
                                 resolve_workers, run_matchup, verdict)

SUMMARY_KEYS = ('games', 'truncated', 'crashes', 'unhealthy', 'healthy', 'rejected_actions', 'bridge_errors',
                'fallbacks', 'defaults', 'candidate', 'opponent_wins_by_slot', 'mean_turns', 'elapsed_s',
                'games_per_minute', 'think_ms_ours')


def _write(path: Path, data: dict) -> None:
    """Publish exclusively: through a temporary file linked into place, never replacing an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2) + '\n'
    publish(path, lambda tmp: Path(tmp).write_text(text))


def run(config_path: Path, out: Path, workers: int, shard: tuple[int, int], only: list[str] | None, quiet: bool) -> int:
    config, sha = load_config(config_path)
    if config.get('status', 'ready') != 'ready':
        print(f'refused: {config_path} has status {config["status"]!r} (declaration only)', file=sys.stderr)
        return 2
    selected = [m for m in config['matchups'] if not only or m['name'] in only]
    refuse_existing(out / 'summary.json', *(out / f'{m["name"]}.json' for m in selected))
    try:
        admission = admit(config)   # DEV declarations only: pinned artifacts, policy identities, power
    except AdmissionRefused as exc:
        print(f'refused: {config_path}: {exc}', file=sys.stderr)
        return 2
    log = None if quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
    summary = {'config': str(config_path), 'config_sha256': sha, 'workers': workers, 'shard': list(shard),
               'matchups': {}}
    healthy = True
    for matchup in selected:
        receipt = run_matchup(config, sha, matchup, workers=workers, shard=shard, log=log, admission=admission)
        _write(out / f'{matchup["name"]}.json', receipt)
        summary['matchups'][matchup['name']] = {k: receipt[k] for k in SUMMARY_KEYS}
        summary['source'], summary['openhex'] = receipt['source'], receipt['openhex']
        summary['engine_backend'] = receipt['engine_backend']
        healthy &= receipt['unhealthy'] == 0
    _write(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return 0 if healthy else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=resolve_workers, default=1, help='positive count or all available cores')
    parser.add_argument('--shard', default='0/1', help='K/N: play seed indices i with i %% N == K')
    parser.add_argument('--matchup', action='append', help='run only this matchup (repeatable)')
    parser.add_argument('--pair', nargs=2, type=Path, metavar=('CANDIDATE', 'CONTROL'))
    parser.add_argument('--merge', nargs='+', type=Path, metavar=('OUT', 'SHARD_DIR'),
                        help='OUT then shard output directories: merge each matchup receipt')
    parser.add_argument('--verdict', nargs=2, type=Path, metavar=('CONFIG', 'RECEIPT_DIR'),
                        help='joint gate verdict of a DEV declaration from its matchup receipts')
    parser.add_argument('--admit-only', type=Path, metavar='CONFIG',
                        help='run the DEV admission of CONFIG (any status) and print its record; plays no game')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)
    try:
        return _dispatch(parser, args)
    except FileExistsError as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 3


def admit_only(config_path: Path) -> int:
    """The DEV admission alone (pinned artifacts, economic binding, every seat, power): rc 0 admitted, 2 refused.

    A dry run for the launcher (``scripts/cython_run.py -- ... --admit-only CONFIG``); it plays no game and writes
    nothing, so it is allowed on a declaration whose status is not yet ``ready``."""
    config, sha = load_config(config_path)
    try:
        record = admit(config)
    except AdmissionRefused as exc:
        print(f'refused: {config_path}: {exc}', file=sys.stderr)
        return 2
    if record is None:
        print(f'refused: {config_path} is not a DEV declaration (role {config.get("role")!r})', file=sys.stderr)
        return 2
    print(json.dumps({'config': str(config_path), 'config_sha256': sha, 'status': config.get('status'),
                      'admission': record}, indent=2))
    return 0


def _dispatch(parser, args) -> int:
    if args.admit_only:
        return admit_only(args.admit_only)
    if args.verdict:
        if args.out:
            refuse_existing(args.out)
        config, _ = load_config(args.verdict[0])
        names = {g[k] for g in [*(config.get('gates') or []), *(config.get('reported') or [])]
                 for k in ('candidate', 'control')}
        receipts = {n: json.loads((args.verdict[1] / f'{n}.json').read_text())
                    for n in sorted(names) if (args.verdict[1] / f'{n}.json').exists()}
        try:
            result = verdict(config, receipts)
        except PairingRefused as exc:
            print(f'verdict refused: {exc}', file=sys.stderr)
            return 2
        if args.out:
            _write(args.out, result)
        print(json.dumps(result, indent=2))
        return 0
    if args.pair:
        if args.out:
            refuse_existing(args.out)
        try:
            result = pair(*(json.loads(p.read_text()) for p in args.pair))
        except PairingRefused as exc:
            print(f'pairing refused: {exc}', file=sys.stderr)
            return 2
        result['receipts'] = [str(p) for p in args.pair]
        if args.out:
            _write(args.out, result)
        print(json.dumps(result, indent=2))
        return 0
    if args.merge:
        out, shards = args.merge[0], args.merge[1:]
        if not shards:
            parser.error('--merge OUT SHARD_DIR [SHARD_DIR ...]')
        names = sorted({p.name for d in shards for p in d.glob('*.json') if p.name != 'summary.json'})
        refuse_existing(*(out / name for name in names))
        try:
            merged_all = {name: merge([json.loads((d / name).read_text()) for d in shards]) for name in names}
        except PairingRefused as exc:
            print(f'merge refused: {exc}', file=sys.stderr)
            return 2
        healthy = True
        for name, merged in merged_all.items():
            _write(out / name, merged)
            healthy &= merged['unhealthy'] == 0
            print(json.dumps({'matchup': name, **{k: merged[k] for k in SUMMARY_KEYS}}, indent=2))
        return 0 if healthy else 1
    if not (args.config and args.out):
        parser.error('--config and --out are required to run games')
    k, _, n = args.shard.partition('/')
    return run(args.config, args.out, args.workers, (int(k), int(n)), args.matchup, args.quiet)


if __name__ == '__main__':
    sys.exit(main())
