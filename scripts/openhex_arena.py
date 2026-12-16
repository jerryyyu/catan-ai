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
power; a ``control_bank`` declaration also refuses on a bank miss, see ``scripts/control_bank.py``), 3 when an output path already exists (checked before any game; every receipt, merge and pairing is
published exclusively through ``scripts/artifact_guard.publish``, so a retry never replaces a completed one).
A config whose ``status`` is not ``ready`` is refused (declarations such as the calibration run).

A DEV declaration with ``control_bank: {path, sha256, control, canary_seeds, max_screens, use}`` never plays its
banked control matchup: the run plays the other matchups plus a canary replay of ``canary_seeds`` control seeds
(``<control>.canary.json``, by shard 0), and ``--verdict`` pairs the candidates against the bank's games of the
same seeds (``docs/CONTROL_BANK.md``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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


TILES_FIELDS = ('tiles_dtype', 'tiles_accel', 'tiles_qualification')


def _ours_policies(config: dict) -> list[str]:
    """Every policy our seats run: ``ours:<policy>`` seats and counted-bridge plugin seats
    (``plugin:tools.openhex.decide_counted:<factory>:<arg>``, resolved by ``decide_counted.seat_policy``), so a
    counted seat is float32-qualified and attested in admission like an ``ours`` seat. An unresolvable counted
    seat refuses."""
    specs = {spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]}
    policies = {spec.split(':', 1)[1] for spec in specs if spec.startswith('ours:')}
    for spec in specs:
        parts = spec.split(':')
        if spec.startswith('plugin:tools.openhex.decide_counted:'):
            from tools.openhex.decide_counted import seat_policy
            policy = seat_policy(parts[2], parts[3] if len(parts) > 3 else None)
            if policy is None:
                raise AdmissionRefused(f'{spec}: unknown counted seat')
            policies.add(policy)
    return sorted(policies)


# Plugin seats that load our tiles nets outside ``make_policy``: bind_tiles qualifies and attests them like an
# ``ours`` policy, keyed by their full seat spec (``scripts.value_swap_seat``: a base policy with a swapped value net;
# ``make`` is Release 13, ``make_r15_seat`` the Release 15 candidate on the Release 14 policy, FACTORY_BASES).
SWAP_MODULE = 'plugin:scripts.value_swap_seat:'
SWAP_PREFIX = SWAP_MODULE + 'make:'


def _swap_seat(spec: str) -> tuple[str, str] | None:
    """(value stem, base policy) of a value-swap plugin seat spec; None for any other spec."""
    if not spec.startswith(SWAP_MODULE):
        return None
    from scripts.value_swap_seat import FACTORY_BASES
    factory, _, stem = spec[len(SWAP_MODULE):].partition(':')
    if factory not in FACTORY_BASES or not stem:
        raise AdmissionRefused(f'{spec}: unknown value-swap seat')
    return stem, FACTORY_BASES[factory]


def _swap_seats(config: dict) -> list[str]:
    specs = {spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]}
    return sorted(spec for spec in specs if _swap_seat(spec))


def _attested(policy: str):
    """The float32-attested seat of ``policy`` (an ``ours`` policy name or a value-swap seat spec)."""
    from catan_ai.arena_tiles import attest
    swap = _swap_seat(policy)
    if swap:
        import random
        from scripts.value_swap_seat import make_planner
        return make_planner(swap[0], random.Random(0), base=swap[1])   # attests under the bound dtype
    from catan_ai.bots import make_policy
    return attest(make_policy(policy, 0))


def _traces(policy: str, seed: int, games: int, dtype: str) -> list[str]:
    swap = _swap_seat(policy)
    if swap:
        from scripts.value_swap_seat import traces as seat_traces
        return seat_traces(swap[0], seed, games, dtype, base=swap[1])
    sys.path.insert(0, str(ROOT / 'scripts'))
    from t14_preflight import traces
    return traces(policy, seed, games, dtype)


def _accel_binary() -> dict:
    from catan_ai.experiments import source_files
    from catan_ai.tiles_value import native_accel_binary
    binary = native_accel_binary()
    if binary is None:
        raise AdmissionRefused('the verified Accelerate kernel is not active')
    digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    if source_files().get('tiles_binary') != digest:
        raise AdmissionRefused('provenance would not record the loaded Accelerate binary')
    return {'tiles_binary': Path(binary).name, 'tiles_binary_sha256': digest}


def bind_tiles(config: dict, environ=os.environ, trace=_traces) -> dict | None:
    """The declared tiles precision, applied before admission and inherited by every spawned worker.

    A config without ``tiles_dtype`` / ``tiles_accel`` / ``tiles_qualification`` is unchanged: ``ENV`` is cleared and
    every policy loads float64 as before (None). A declaring DEV config must declare all three (float32, true,
    {seed, games}) and run with ``CATAN_TILES_ACCEL=1``. Its matched control runs first: for every ``ours`` policy,
    ``games`` seeded self-play action traces (scripts/t14_preflight.traces) float64 NumPy vs float32 Accelerate must be
    identical. Then ``ENV`` is set, so ``catan_ai.bots.make_policy`` builds each seat float32 and refuses unless the
    T12s and P1 nets attest float32 + Accelerate (in admission and in each worker). The record is sealed into every
    receipt as ``admission.tiles``. Value-swap plugin seats (``SWAP_MODULE``) are qualified and attested the same way,
    keyed by their seat spec."""
    from catan_ai.arena_tiles import ENV, identity
    environ.pop(ENV, None)
    declared = [k for k in TILES_FIELDS if k in config]
    if not declared:
        return None
    if (config.get('role') != 'dev' or config.get('tiles_dtype') != 'float32' or config.get('tiles_accel') is not True
            or not isinstance(config.get('tiles_qualification'), dict)):
        raise AdmissionRefused('a tiles declaration is a DEV config with tiles_dtype float32, tiles_accel true and '
                               'tiles_qualification {seed, games}, all together')
    if environ.get('CATAN_TILES_ACCEL') != '1':
        raise AdmissionRefused('this declaration runs float32 on Accelerate; CATAN_TILES_ACCEL=1 is not set')
    q = config['tiles_qualification']
    seed, games = q.get('seed'), q.get('games')
    if not (isinstance(seed, int) and isinstance(games, int) and games >= 1):
        raise AdmissionRefused('tiles_qualification needs integer seed and games >= 1')
    binary = _accel_binary()
    qualification = {}
    seats = _ours_policies(config) + _swap_seats(config)
    for policy in seats:
        control, candidate = trace(policy, seed, games, 'float64'), trace(policy, seed, games, 'float32')
        differ = [seed + i for i, (a, b) in enumerate(zip(control, candidate, strict=True)) if a != b]
        qualification[policy] = {'seed': seed, 'games': games, 'differing_seeds': differ, 'pass': not differ,
                                 'float64_sha256': hashlib.sha256(''.join(control).encode()).hexdigest(),
                                 'float32_sha256': hashlib.sha256(''.join(candidate).encode()).hexdigest()}
        if differ:
            print(json.dumps({policy: qualification[policy]}), file=sys.stderr)   # a failed bar is a result
            raise AdmissionRefused(f'{policy}: float32 Accelerate traces differ from float64 on seeds {differ}')
    environ[ENV] = 'float32'
    identities = {}
    for policy in seats:
        try:
            identities[policy] = identity(_attested(policy))
        except ValueError as exc:
            environ.pop(ENV, None)
            raise AdmissionRefused(f'{policy if policy.startswith(SWAP_MODULE) else "ours:" + policy}: {exc}') from exc
    return {'tiles_dtype': 'float32', 'tiles_accel': True, **binary, 'identities': identities,
            'qualification': qualification}


def admit_with_tiles(config: dict) -> dict | None:
    """``admit`` after ``bind_tiles``; a declaring config's record carries ``tiles``."""
    tiles = bind_tiles(config)
    record = admit(config)
    if tiles is not None:
        if record is None:
            raise AdmissionRefused('a tiles declaration must be a DEV config')
        record['tiles'] = tiles
    return record


def _write(path: Path, data: dict) -> None:
    """Publish exclusively: through a temporary file linked into place, never replacing an existing path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2) + '\n'
    publish(path, lambda tmp: Path(tmp).write_text(text))


def _open_bank(config: dict):
    """(plan, bank) of a declaration with ``control_bank`` (scripts/control_bank.py), else None; refuses on any
    pin, K, seed-coverage or seat mismatch."""
    from scripts.control_bank import open_bank
    return open_bank(config, ROOT)


def _play_canary(config: dict, sha: str, block: dict, bank: dict, admission: dict | None, workers: int) -> dict:
    """Replay the declaration's canary sample of the banked control fresh, under this run's admission."""
    from catan_ai.engine import BACKEND
    from scripts.control_bank import CANARY_KIND, canary_seeds, compare_rows, lookup
    from scripts.openhex_build import verify
    from tools.openhex.arena import run_games, source_revision
    control = next(m for m in config['matchups'] if m['name'] == block['control'])
    first, count = config['seeds']
    seeds = canary_seeds(sha, list(range(first, first + count)), block['canary_seeds'])
    specs = [control['candidate'], *control['opponents']]
    max_actions = int(config.get('max_actions', 5000))
    rows = [row for row, _ in run_games([(s, r, specs, max_actions) for s in seeds for r in range(4)], workers)]
    return {'kind': CANARY_KIND, 'config_sha256': sha, 'bank_sha256': block['sha256'], 'bank': bank['name'],
            'matchup': {'name': control['name'], 'candidate': control['candidate'],
                        'opponents': list(control['opponents'])},
            'seeds': seeds, 'source': source_revision(), 'openhex': verify(), 'engine_backend': BACKEND,
            'admission': admission, 'comparison': compare_rows(lookup(bank, seeds), rows), 'per_game': rows}


def run(config_path: Path, out: Path, workers: int, shard: tuple[int, int], only: list[str] | None, quiet: bool) -> int:
    from scripts.control_bank import BankRefused, check_identity, control_identity, pre_game_stand_in
    config, sha = load_config(config_path)
    if config.get('status', 'ready') != 'ready':
        print(f'refused: {config_path} has status {config["status"]!r} (declaration only)', file=sys.stderr)
        return 2
    try:
        banked = _open_bank(config)
    except BankRefused as exc:
        print(f'refused: {config_path}: {exc}', file=sys.stderr)
        return 2
    skip = banked[0]['control'] if banked else None
    if skip and only and skip in only:
        print(f'refused: {skip} is served from the control bank; it is never played in this declaration',
              file=sys.stderr)
        return 2
    selected = [m for m in config['matchups'] if (not only or m['name'] in only) and m['name'] != skip]
    canary_path = out / f'{skip}.canary.json' if skip and shard[0] == 0 else None
    refuse_existing(out / 'summary.json', *(out / f'{m["name"]}.json' for m in selected),
                    *([canary_path] if canary_path else []))
    try:
        admission = admit_with_tiles(config)   # DEV declarations only: pinned artifacts, policy identities, power
        if banked:   # a bank miss refuses before any game (the catanrl probe is compared again in the verdict)
            control = next(m for m in config['matchups'] if m['name'] == skip)
            check_identity(banked[1], control_identity(pre_game_stand_in(control, admission, config)),
                           ignore=('catanrl',))
    except (AdmissionRefused, BankRefused) as exc:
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
    if canary_path:   # shard 0 (or the unsharded run) replays the whole canary sample once
        canary = _play_canary(config, sha, banked[0], banked[1], admission, workers)
        _write(canary_path, canary)
        summary['canary'] = {k: v for k, v in canary['comparison'].items() if k != 'differing'}
        healthy &= canary['comparison']['identical']
    _write(out / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return 0 if healthy else 1


def banked_verdict(config: dict, config_sha: str, receipt_dir: Path, receipts: dict[str, dict]) -> dict:
    """``verdict`` of a banked declaration: the banked control receipt is rebuilt from the bank and the screen's own
    candidate receipt (``control_bank.banked_receipt``) once the bank pin, the control identity (catanrl included)
    and the canary replay all check out. Refuses (PairingRefused) on a fresh control receipt next to a bank, a
    missing canary, any identity mismatch, any missing seed or any canary game that differs."""
    from scripts.control_bank import BankRefused, banked_receipt, check_canary
    try:
        block, bank = _open_bank(config)
        name = block['control']
        if name in receipts:
            raise BankRefused(f'{name} is served from the bank, but a played {name}.json is in {receipt_dir}')
        gate = next(g for g in config['gates'] if g['control'] == name)
        if gate['candidate'] not in receipts:
            raise BankRefused(f'receipt {gate["candidate"]!r} missing')
        template = receipts[gate['candidate']]
        canary_path = receipt_dir / f'{name}.canary.json'
        if not canary_path.exists():
            raise BankRefused(f'the canary receipt {canary_path} is missing')
        canary = check_canary(bank, block, json.loads(canary_path.read_text()), config_sha, template)
        control = next(m for m in config['matchups'] if m['name'] == name)
        receipts = {**receipts, name: banked_receipt(bank, block, template, control)}
    except BankRefused as exc:
        raise PairingRefused(str(exc)) from exc
    result = verdict(config, receipts)
    result['control_bank'] = {'name': bank['name'], 'sha256': block['sha256'], 'control': name, 'use': block['use'],
                              'max_screens': block['max_screens'], 'canary': canary}
    return result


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
        record = admit_with_tiles(config)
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
        config, config_sha = load_config(args.verdict[0])
        names = {g[k] for g in [*(config.get('gates') or []), *(config.get('reported') or [])]
                 for k in ('candidate', 'control')}
        receipts = {n: json.loads((args.verdict[1] / f'{n}.json').read_text())
                    for n in sorted(names) if (args.verdict[1] / f'{n}.json').exists()}
        try:
            result = (banked_verdict(config, config_sha, args.verdict[1], receipts) if 'control_bank' in config
                      else verdict(config, receipts))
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
        names = sorted({p.name for d in shards for p in d.glob('*.json')
                        if p.name != 'summary.json' and not p.name.endswith('.canary.json')})
        canaries = sorted(p for d in shards for p in d.glob('*.canary.json'))
        refuse_existing(*(out / name for name in names), *(out / p.name for p in canaries))
        if len({p.name for p in canaries}) != len(canaries):
            print('merge refused: a canary receipt in more than one shard', file=sys.stderr)
            return 2
        try:
            merged_all = {name: merge([json.loads((d / name).read_text()) for d in shards]) for name in names}
        except PairingRefused as exc:
            print(f'merge refused: {exc}', file=sys.stderr)
            return 2
        healthy = True
        for path in canaries:   # played once, by shard 0; copied unchanged
            canary = json.loads(path.read_text())
            _write(out / path.name, canary)
            healthy &= canary['comparison']['identical']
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
