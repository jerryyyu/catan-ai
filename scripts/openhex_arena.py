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


# A multi-arm declaration (``arms``: {name: {matchups, gate, reported, checkpoint}}) shares one control between arms
# whose checkpoints may not exist when it is declared. An arm is
#   * pending while any of its checkpoint pins is a ``pending: ...`` string (its offline gate has not passed),
#   * dropped once it carries ``dropped`` (the sealed offline-gate receipt that failed it), and
#   * live otherwise: its pins must then equal the seat module's pins and the bytes on disk.
# ``arm_scope`` keeps the matchups, gates, reported pairs and artifacts that belong to no arm or to a live arm, and
# leaves ``multiplicity`` / ``analysis`` as declared (the correction stays over every declared arm). ``--admit-only``
# admits the live arms and lists the others; a run or verdict refuses while any arm is pending.
PENDING_PREFIX = 'pending'


def _pending(value) -> bool:
    return isinstance(value, str) and value.startswith(PENDING_PREFIX)


def _arm_pins(config: dict, arm: dict) -> dict:
    """{label: declared pin} of an arm's checkpoint (a value-net artifact or a torch head file)."""
    ck = arm['checkpoint']
    if ck['kind'] == 'value':
        art = config['artifacts'][ck['artifact']]
        return {f'{ck["artifact"]}.npz_sha256': art['npz_sha256'], f'{ck["artifact"]}.meta_sha256': art['meta_sha256']}
    if ck['kind'] == 'head':
        return {ck['path']: ck['sha256']}
    raise AdmissionRefused(f'unknown arm checkpoint kind {ck["kind"]!r}')


def _check_live_arm(config: dict, name: str, arm: dict) -> None:
    """A live arm's declared pins equal its seat module's pins (the bytes are checked by admission / the loader)."""
    ck = arm['checkpoint']
    if ck['kind'] == 'value':
        from scripts.value_swap_seat import PINS
        art = config['artifacts'][ck['artifact']]
        seat_pin = PINS.get(art['stem'])
        if seat_pin is None or tuple(seat_pin[1:3]) != (art['npz_sha256'], art['meta_sha256']):
            raise AdmissionRefused(f'arm {name}: {art["stem"]} is unpinned or its pins differ from value_swap_seat.PINS')
    else:
        from scripts.tiles_prior_seat import PINS
        if PINS.get(ck['path']) != ck['sha256']:
            raise AdmissionRefused(f'arm {name}: {ck["path"]} is unpinned or its pin differs from tiles_prior_seat.PINS')
        full = ROOT / ck['path']
        if not full.exists() or hashlib.sha256(full.read_bytes()).hexdigest() != ck['sha256']:
            raise AdmissionRefused(f'arm {name}: {ck["path"]} is missing or its sha256 differs from the declared pin')


def arm_scope(config: dict, allow_pending: bool = False) -> tuple[dict, dict | None]:
    """(the config restricted to its live arms, {live, pending, dropped}); a config without ``arms`` is unchanged."""
    arms = config.get('arms')
    if not arms:
        return config, None
    names = {m['name'] for m in config['matchups']}
    fields = {g['field'] for g in [*(config.get('gates') or []), *(config.get('reported') or [])]}
    state = {'live': [], 'pending': {}, 'dropped': {}}
    owned_m, owned_f, owned_a, dead_m, dead_f, dead_a = set(), set(), set(), set(), set(), set()
    for name, arm in sorted(arms.items()):
        if not set(arm['matchups']) <= names or not {arm['gate'], arm['reported']} <= fields:
            raise AdmissionRefused(f'arm {name}: names a matchup, gate or reported field the config does not declare')
        artifact = arm['checkpoint'].get('artifact')
        if set(arm['matchups']) & owned_m or {arm['gate'], arm['reported']} & owned_f or artifact in owned_a:
            raise AdmissionRefused(f'arm {name}: shares a matchup, field or artifact with another arm')
        owned_m |= set(arm['matchups'])
        owned_f |= {arm['gate'], arm['reported']}
        owned_a |= {artifact} - {None}
        pins = _arm_pins(config, arm)
        if arm.get('dropped'):
            state['dropped'][name] = arm['dropped']
        elif any(_pending(v) for v in pins.values()):
            state['pending'][name] = sorted(k for k, v in pins.items() if _pending(v))
        else:
            _check_live_arm(config, name, arm)
            state['live'].append(name)
            continue
        dead_m |= set(arm['matchups'])
        dead_f |= {arm['gate'], arm['reported']}
        dead_a |= {artifact} - {None}
    if state['pending'] and not allow_pending:
        raise AdmissionRefused(f'arms {sorted(state["pending"])} are pending (checkpoint not pinned: offline gate '
                               'undecided); bind each pin or record the arm as dropped before any game')
    control_only = not state['live'] and allow_pending and bool(state['pending'])
    if not state['live'] and not control_only:
        raise AdmissionRefused('no live arm: every arm is pending or dropped')
    scoped = dict(config)
    scoped['matchups'] = [m for m in config['matchups'] if m['name'] not in dead_m]
    # --admit-only with every arm pending admits the shared control seats only; the declared gates stay for the power
    # check (a property of the seed block), and no gate can be read because a run or verdict refuses while pending.
    scoped['gates'] = list(config['gates']) if control_only else [g for g in config['gates'] if g['field'] not in dead_f]
    scoped['reported'] = [r for r in config.get('reported') or [] if r['field'] not in dead_f]
    scoped['artifacts'] = {k: v for k, v in config['artifacts'].items() if k not in dead_a}
    return scoped, state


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


def run(config_path: Path, out: Path, workers: int, shard: tuple[int, int], only: list[str] | None, quiet: bool) -> int:
    config, sha = load_config(config_path)
    if config.get('status', 'ready') != 'ready':
        print(f'refused: {config_path} has status {config["status"]!r} (declaration only)', file=sys.stderr)
        return 2
    try:
        config, _arms = arm_scope(config)   # a pending arm refuses the run; dropped arms play no game
    except AdmissionRefused as exc:
        print(f'refused: {config_path}: {exc}', file=sys.stderr)
        return 2
    unknown = sorted(set(only or ()) - {m['name'] for m in config['matchups']})
    if unknown:
        print(f'refused: {config_path}: matchups {unknown} are not declared or belong to a dropped arm', file=sys.stderr)
        return 2
    selected = [m for m in config['matchups'] if not only or m['name'] in only]
    refuse_existing(out / 'summary.json', *(out / f'{m["name"]}.json' for m in selected))
    try:
        admission = admit_with_tiles(config)   # DEV declarations only: pinned artifacts, policy identities, power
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
        config, arms = arm_scope(config, allow_pending=True)   # admits the live arms; pending ones are listed
        record = admit_with_tiles(config)
    except AdmissionRefused as exc:
        print(f'refused: {config_path}: {exc}', file=sys.stderr)
        return 2
    if record is None:
        print(f'refused: {config_path} is not a DEV declaration (role {config.get("role")!r})', file=sys.stderr)
        return 2
    out = {'config': str(config_path), 'config_sha256': sha, 'status': config.get('status'), 'admission': record}
    if arms is not None:
        out['arms'] = {**arms, 'refused': {k: f'pending: {v}' for k, v in arms['pending'].items()}}
        for name in arms['pending']:
            print(f'refused arm {name}: pending ({", ".join(arms["pending"][name])})', file=sys.stderr)
    print(json.dumps(out, indent=2))
    return 0


def _dispatch(parser, args) -> int:
    if args.admit_only:
        return admit_only(args.admit_only)
    if args.verdict:
        if args.out:
            refuse_existing(args.out)
        config, _ = load_config(args.verdict[0])
        try:
            config, _arms = arm_scope(config)   # the run's scoped declaration; dropped arms have no receipts
        except AdmissionRefused as exc:
            print(f'verdict refused: {exc}', file=sys.stderr)
            return 2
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
