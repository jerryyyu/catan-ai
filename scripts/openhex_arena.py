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
published exclusively through ``scripts/artifact_guard.publish``, so a retry never replaces a completed one), 4 when
one game ran for 10 minutes (``ARENA STALLED`` with its seed; that arm writes no receipt).
A config whose ``status`` is not ``ready`` is refused (declarations such as the calibration run).

"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
from catan_ai.arena_tiles import ENV, attest, identity
from scripts import arena_watch
from scripts.artifact_guard import publish, refuse_existing
from scripts.seats import Closer, Fast, Seat, Stock, build, encoder_v3, parse, traces
from scripts.tiles_near_tie import near_tie
from scripts.value_swap_seat import native_kernel_v3
from tools.openhex import arena
from tools.openhex.arena import (DEV_ROLE, SD_FLOOR, AdmissionRefused, PairingRefused, admit,
                                 load_config, merge, pair, receipt_p95, resolve_workers, row_healthy, run_matchup,
                                 verdict)

SUMMARY_KEYS = ('games', 'truncated', 'crashes', 'unhealthy', 'healthy', 'rejected_actions', 'bridge_errors',
                'fallbacks', 'defaults', 'candidate', 'opponent_wins_by_slot', 'mean_turns', 'elapsed_s',
                'games_per_minute', 'think_ms_ours')


TILES_FIELDS = ('tiles_dtype', 'tiles_accel', 'tiles_qualification')


def tile_seats(config: dict) -> dict[str, Seat]:
    """Every seat of ours in the declaration, keyed by policy name or, when it swaps value nets, by its spec."""
    found: dict[str, Seat] = {}
    for spec in {spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]}:
        try:
            seat = parse(spec)
        except ValueError as exc:
            raise AdmissionRefused(f'{spec}: {exc}') from exc
        if seat is not None:
            found[seat.policy if isinstance(seat, Stock) else spec] = seat
    return dict(sorted(found.items()))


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


def _accel_binary_v3() -> dict:
    """The verified encoder-v3 kernel identity, for a declaration that seats an encoder-v3 net."""
    kernel = native_kernel_v3()
    if kernel is None:
        raise AdmissionRefused('an encoder-v3 seat needs the verified v3 Accelerate kernel (scripts/_tiles_accel_v3.c)')
    return kernel


NEAR_TIE_MAX_TOLERANCE = 1e-6   # tiles_qualification.near_tie: the widest rounding tie an opt-in may accept
NEAR_TIE_GAMES_PER_TIE = 8      # and at most one accepted near-tie game per 8 qualification games


def _near_tie_policy(q: dict, games: int) -> tuple[float, int]:
    """(tolerance, cap) of the declaration's opt-in ``tiles_qualification.near_tie`` {tolerance, max_games}; (0, 0)
    when absent, which keeps the strict rule (any differing trace refuses)."""
    spec = q.get('near_tie')
    if spec is None:
        return 0.0, 0
    if not isinstance(spec, dict):
        spec = {}
    tol, cap = spec.get('tolerance'), spec.get('max_games')
    if (set(spec) != {'tolerance', 'max_games'} or not isinstance(tol, float) or not 0 < tol <= NEAR_TIE_MAX_TOLERANCE
            or not isinstance(cap, int) or isinstance(cap, bool) or not 1 <= cap <= games // NEAR_TIE_GAMES_PER_TIE):
        raise AdmissionRefused(f'tiles_qualification.near_tie must be {{tolerance in (0, {NEAR_TIE_MAX_TOLERANCE}], '
                               f'max_games in [1, games // {NEAR_TIE_GAMES_PER_TIE}]}}')
    return tol, cap


def _qualify(seat: Seat, seed: int, games: int, tolerance: float, cap: int) -> dict:
    """The float64 NumPy vs float32 Accelerate trace record of one seat. It passes when every game is identical, or
    when at most ``cap`` differ and each first divergence is a rounding tie of a trade offer."""
    control, candidate = traces(seat, seed, games, 'float64'), traces(seat, seed, games, 'float32')
    differ = [seed + i for i, (a, b) in enumerate(zip(control, candidate, strict=True)) if a != b]
    record = {'seed': seed, 'games': games, 'differing_seeds': differ, 'pass': not differ,
              'float64_sha256': hashlib.sha256(''.join(control).encode()).hexdigest(),
              'float32_sha256': hashlib.sha256(''.join(candidate).encode()).hexdigest()}
    if not differ or not cap:
        return record
    probed = isinstance(seat, Fast | Closer) and len(differ) <= cap
    ties = [near_tie(functools.partial(build, seat), s, tolerance) for s in differ] if probed else []
    return {**record, 'near_ties': ties, 'pass': bool(ties) and all(tie['accepted'] for tie in ties)}


def _sealed_identity(seat: Seat) -> dict:
    """What the built, attested seat reports about itself: nets, kernels and the settings of its layers."""
    bot = attest(build(seat, 0))
    if isinstance(seat, Stock):
        return identity(bot)
    reported = bot.admission_identity()
    sealed = {key: reported[key] for key in ('closer_dc', 'lookahead', 'two_nets') if key in reported}
    if 'two_nets' in sealed:
        sealed['turn_net'] = bot.turn_net_identity()
    return identity(bot) | sealed


def bind_tiles(config: dict, environ=os.environ) -> dict | None:
    """The declared tiles precision, applied before admission and inherited by every spawned worker.

    A config without ``TILES_FIELDS`` clears ``ENV`` and loads float64 (None). A declaring DEV config names all three
    and runs with ``CATAN_TILES_ACCEL=1``; every seat of ours must then pass ``_qualify`` before ``ENV`` is set, after
    which each build refuses unless its nets attest float32 on Accelerate. The record is sealed as
    ``admission.tiles``."""
    environ.pop(ENV, None)
    if not any(k in config for k in TILES_FIELDS):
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
    seats = tile_seats(config)
    binary = _accel_binary() | (_accel_binary_v3() if any(map(encoder_v3, seats.values())) else {})
    tolerance, cap = _near_tie_policy(q, games)
    qualification = {}
    for name, seat in seats.items():
        qualification[name] = record = _qualify(seat, seed, games, tolerance, cap)
        if record['differing_seeds']:
            print(json.dumps({name: record}), file=sys.stderr)   # a failed bar is a result
        if not record['pass']:
            raise AdmissionRefused(f'{name}: float32 Accelerate traces differ from float64 on seeds '
                                   f'{record["differing_seeds"]}')
    environ[ENV] = 'float32'
    identities = {}
    for name, seat in seats.items():
        try:
            identities[name] = _sealed_identity(seat)
        except ValueError as exc:
            environ.pop(ENV, None)
            raise AdmissionRefused(f'{name}: {exc}') from exc
    return {'tiles_dtype': 'float32', 'tiles_accel': True, **binary, 'identities': identities,
            'qualification': qualification}


GOODSETTLER_SEAT = 'plugin:tools.openhex.goodsettler:make'
GOODSETTLER_ARGS = ('uniform',)   # the seat that cleared the legality and fidelity gates (tools/openhex/GOODSETTLER.md)
GOODSETTLER_IDENTITY = ('engine_sha256', 'torch', 'source', 'weights_sha256')   # required in every sealed identity


def _goodsettler_seats(config: dict) -> list[str]:
    specs = {spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]}
    return sorted(spec for spec in specs if spec == GOODSETTLER_SEAT or spec.startswith(GOODSETTLER_SEAT + ':'))


def admit_goodsettler(config: dict) -> tuple[dict, dict]:
    """(the config ``arena.admit`` sees, {spec: sealed policy}) for a DEV config with GoodSettler opponents.

    ``arena.admit`` admits a plugin seat only by a declared artifact stem (and the pinned catanrl seat); its source is
    a pinned Release 13 dependency (``hybrid_serving.DEPENDENCIES``), so the GoodSettler seat is admitted here: only
    the validated argument (``GOODSETTLER_ARGS``), only as an opponent, and only after this process's GoodSettler
    worker has verified its pinned source and weights (``goodsettler.runtime``), whose identity is sealed per spec. Every other
    seat, the artifacts and the power go through ``arena.admit`` unchanged on the config without the GoodSettler
    opponents; the games still play the full declared lineups."""
    seats = _goodsettler_seats(config)
    if not seats or config.get('role') != 'dev':
        return config, {}
    for spec in seats:
        if spec[len(GOODSETTLER_SEAT) + 1:] not in GOODSETTLER_ARGS:
            raise AdmissionRefused(f'{spec}: only the validated GoodSettler seat {GOODSETTLER_ARGS} is admitted')
    if any(m['candidate'] in seats for m in config['matchups']):
        raise AdmissionRefused('a GoodSettler seat is admitted only as an opponent')
    ident = probe_goodsettler((config.get('goodsettler_runtime') or {}).get('torch'), seats[0])
    rest = dict(config, matchups=[dict(m, opponents=[o for o in m['opponents'] if o not in seats])
                                  for m in config['matchups']])
    return rest, {spec: {'goodsettler': dict(ident)} for spec in seats}


def probe_goodsettler(declared, where: str) -> dict:
    """This process's pinned PyTorch GoodSettler worker identity, refused unless complete and on the declared torch."""
    if not isinstance(declared, str) or not declared:
        raise AdmissionRefused('a config with GoodSettler seats declares goodsettler_runtime.torch')
    from tools.openhex import goodsettler
    try:
        ident = goodsettler.runtime(os.getpid()).identity   # Worker() refuses other source, weights or threads
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        raise AdmissionRefused(f'{where}: {exc}') from exc
    missing = [k for k in GOODSETTLER_IDENTITY if not ident.get(k)]
    if missing:
        raise AdmissionRefused(f'{where}: GoodSettler identity lacks {missing}')
    if ident['torch'] != declared:
        raise AdmissionRefused(f'{where}: GoodSettler torch {ident["torch"]} is not the declared {declared}')
    return dict(ident)


# The C++/Accelerate FP32 GoodSettler backend (#481, tools/openhex/goodsettler_accel.py) is a separately qualified
# opponent, never an alias of the pinned PyTorch seat: its own spec, its own sealed identity (backend, binary and
# source sha256 of the compiled library, Accelerate linked, pinned GoodSettler source/weights/engine) and its own
# admission. A screen may seat it only once the qualification (experiments/gs-accel-qualification.json: parity
# sample and strength equivalence vs the PyTorch seat) has passed for that exact binary, recorded in
# GOODSETTLER_ACCEL_QUALIFIED; the qualification's own equivalence config is the one exception
# (goodsettler_accel_runtime.purpose == 'qualification'). See docs/SCREEN_LAUNCH.md.
GOODSETTLER_ACCEL_SEAT = 'plugin:tools.openhex.goodsettler_accel:make'
GOODSETTLER_ACCEL_ARGS = ('uniform',)   # the stock seat's validated argument; the qualification measures only it
GOODSETTLER_ACCEL_IDENTITY = ('backend', 'source', 'weights_sha256', 'config_sha256', 'engine_sha256',
                              'accel_source_sha256', 'accel_binary_sha256')
GOODSETTLER_ACCEL_QUALIFIED = ROOT / 'tools/openhex/goodsettler_accel_qualified.json'
GOODSETTLER_ACCEL_QUALIFICATION = 'experiments/gs-accel-qualification.json'


def _goodsettler_accel_seats(config: dict) -> list[str]:
    specs = {spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]}
    return sorted(s for s in specs if s == GOODSETTLER_ACCEL_SEAT or s.startswith(GOODSETTLER_ACCEL_SEAT + ':'))


def qualified_accel_binaries(path: Path = GOODSETTLER_ACCEL_QUALIFIED) -> dict:
    """{binary sha256: record} of accel builds whose qualification verdict is PASS (committed records only)."""
    records = (json.loads(path.read_text()).get('qualified') or []) if path.exists() else []
    return {r['binary_sha256']: r for r in records if r.get('verdict') == 'PASS' and r.get('binary_sha256')}


def probe_goodsettler_accel(block: dict, where: str) -> dict:
    """This process's accel GoodSettler identity, refused unless complete, Accelerate-linked and the declared build.

    ``block`` is the config's ``goodsettler_accel_runtime``: ``binary_sha256`` and ``source_sha256`` of the build
    (``goodsettler_accel.verify``: the local binary and receipt match the C++ source). Pinned GoodSettler source,
    weights and engine are verified by ``AccelRuntime`` itself (``_verify_goodsettler_home``)."""
    declared = {k: block.get(k) for k in ('binary_sha256', 'source_sha256')}
    if not all(isinstance(v, str) and len(v) == 64 for v in declared.values()):
        raise AdmissionRefused('a config with accel GoodSettler seats declares goodsettler_accel_runtime.binary_sha256 '
                               'and source_sha256')
    from tools.openhex import goodsettler_accel
    try:
        ident = dict(goodsettler_accel.runtime(os.getpid()).identity)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        raise AdmissionRefused(f'{where}: {exc}') from exc
    missing = [k for k in GOODSETTLER_ACCEL_IDENTITY if not ident.get(k)]
    if missing:
        raise AdmissionRefused(f'{where}: accel GoodSettler identity lacks {missing}')
    if ident.get('accelerate') is not True:
        raise AdmissionRefused(f'{where}: accel GoodSettler binary is not linked against Accelerate')
    if ident['backend'] != 'accel-fp32' or ident.get('threads') != 1:
        raise AdmissionRefused(f'{where}: accel GoodSettler backend {ident["backend"]!r} threads {ident.get("threads")}')
    pins = {'source': goodsettler_accel.SOURCE_COMMIT, 'weights_sha256': goodsettler_accel.WEIGHTS_SHA256,
            'config_sha256': goodsettler_accel.CONFIG_SHA256}
    for key, pin in pins.items():
        if ident[key] != pin:
            raise AdmissionRefused(f'{where}: accel GoodSettler {key} {ident[key]} is not the pinned {pin}')
    for key, got in (('binary_sha256', ident['accel_binary_sha256']), ('source_sha256', ident['accel_source_sha256'])):
        if got != declared[key]:
            raise AdmissionRefused(f'{where}: accel GoodSettler {key} {got} is not the declared {declared[key]}')
    return ident


def admit_goodsettler_accel(config: dict, qualified=qualified_accel_binaries) -> tuple[dict, dict]:
    """(the config without the accel GoodSettler opponents, {spec: sealed policy}) for a DEV config seating them.

    Mirrors ``admit_goodsettler``: only ``GOODSETTLER_ACCEL_ARGS``, only as an opponent, only after this process's
    accel runtime reports the declared, Accelerate-linked build on the pinned source and weights; and only for a
    binary whose qualification passed (``qualified``) unless this is the qualification's own equivalence run."""
    seats = _goodsettler_accel_seats(config)
    if not seats or config.get('role') != 'dev':
        return config, {}
    for spec in seats:
        if spec[len(GOODSETTLER_ACCEL_SEAT) + 1:] not in GOODSETTLER_ACCEL_ARGS:
            raise AdmissionRefused(f'{spec}: only the validated accel GoodSettler seat {GOODSETTLER_ACCEL_ARGS} '
                                   'is admitted')
    if any(m['candidate'] in seats for m in config['matchups']):
        raise AdmissionRefused('an accel GoodSettler seat is admitted only as an opponent')
    block = config.get('goodsettler_accel_runtime') or {}
    ident = probe_goodsettler_accel(block, seats[0])
    if block.get('purpose') == 'qualification':
        if block.get('qualification') != GOODSETTLER_ACCEL_QUALIFICATION:
            raise AdmissionRefused(f'a qualification run names {GOODSETTLER_ACCEL_QUALIFICATION}')
        qual = json.loads((ROOT / GOODSETTLER_ACCEL_QUALIFICATION).read_text())
        canonical = (qual.get('equivalence') or {}).get('config')
        if not canonical or config != json.loads((ROOT / canonical).read_text()):
            # Codex HOLD on #520 @8485a64: a name and purpose are not enough; only the full canonical declaration
            # (seeds, lineups, runtime, every field) is exempt, so an altered copy is refused.
            raise AdmissionRefused(f'{config.get("name")} is not the qualification\'s canonical equivalence '
                                   f'declaration ({canonical})')
        status = 'qualifying'
    else:
        record = qualified().get(ident['accel_binary_sha256'])
        if record is None:
            raise AdmissionRefused(f'{seats[0]}: accel binary {ident["accel_binary_sha256"][:12]} has no PASS '
                                   f'qualification ({GOODSETTLER_ACCEL_QUALIFICATION}); use the PyTorch seat')
        status = f'qualified ({record.get("verdict_sha256", "?")[:12]})'
    rest = dict(config, matchups=[dict(m, opponents=[o for o in m['opponents'] if o not in seats])
                                  for m in config['matchups']])
    return rest, {spec: {'goodsettler_accel': ident, 'variant': spec[len(GOODSETTLER_ACCEL_SEAT) + 1:],
                         'qualification': status} for spec in seats}


def check_goodsettler_rows(receipt: dict) -> None:
    """Refuse a receipt whose GoodSettler seats did not run the sealed GoodSettler runtime.

    For a DEV receipt whose matchup seats a GoodSettler spec: the admission must seal that spec's identity, and in
    every game row, at every turn-order position the declared lineup gives that spec under the row's rotation
    (``arena.seat_assignment``), the seat's reported runtime (``plugin_diagnostics[position].runtime``: the pool
    process's own worker) must be present and equal the sealed identity (engine sha256, torch, numpy, source, weights,
    threads). Run before a receipt is written and on every receipt read for pairing, merging and verdict."""
    from tools.openhex.arena import seat_assignment
    matchup = receipt.get('matchup') or {}
    specs = [matchup.get('candidate'), *(matchup.get('opponents') or [])]
    kinds = {}   # spec -> (sealed policy key, required identity keys); the accel backend is sealed separately
    for s in specs:
        if isinstance(s, str) and (s == GOODSETTLER_SEAT or s.startswith(GOODSETTLER_SEAT + ':')):
            kinds[s] = ('goodsettler', GOODSETTLER_IDENTITY)
        elif isinstance(s, str) and (s == GOODSETTLER_ACCEL_SEAT or s.startswith(GOODSETTLER_ACCEL_SEAT + ':')):
            kinds[s] = ('goodsettler_accel', GOODSETTLER_ACCEL_IDENTITY)
    gs = set(kinds)
    if not gs or (receipt.get('config') or {}).get('role') != 'dev':
        return
    policies = (receipt.get('admission') or {}).get('policies') or {}
    sealed = {s: (policies.get(s) or {}).get(kinds[s][0]) for s in gs}
    for spec, ident in sealed.items():
        if not isinstance(ident, dict) or any(not ident.get(k) for k in kinds[spec][1]):
            raise PairingRefused(f'{matchup.get("name")}: no sealed GoodSettler identity for {spec}')
        if kinds[spec][0] == 'goodsettler_accel' and ident.get('accelerate') is not True:
            raise PairingRefused(f'{matchup.get("name")}: sealed accel GoodSettler identity lacks Accelerate')
    for row in receipt.get('per_game') or []:
        where = f'{matchup.get("name")} seed {row.get("seed")} rotation {row.get("rotation")}'
        try:
            seated = seat_assignment(specs, row['rotation'])
        except (KeyError, ValueError) as exc:
            raise PairingRefused(f'{where}: {exc}') from exc
        if row.get('seats') != seated:
            raise PairingRefused(f'{where}: seating differs from the declared lineup')
        diagnostics = row.get('plugin_diagnostics') or {}
        for position, spec in enumerate(seated):
            if spec not in gs:
                continue
            runtime = (diagnostics.get(str(position)) or {}).get('runtime')
            if runtime is None:
                raise PairingRefused(f'{where}: GoodSettler position {position} reports no runtime identity')
            if runtime != sealed[spec]:
                differ = sorted(k for k in set(runtime) | set(sealed[spec]) if runtime.get(k) != sealed[spec].get(k))
                raise PairingRefused(f'{where}: GoodSettler position {position} runtime differs from the seal '
                                     f'({", ".join(differ)})')


def _checked(receipt: dict) -> dict:
    check_goodsettler_rows(receipt)
    return receipt


TOTAL_KEYS = ('games', 'truncated', 'crashes', 'unhealthy', 'rejected_actions', 'bridge_errors', 'fallbacks',
              'defaults')


def check_totals(receipt: dict, name: str) -> dict:
    """Refuse a receipt whose summary totals differ from its per-game rows (health recomputed from the raw fields,
    as ``arena.row_healthy``). ``arena.verdict`` reads ``rejected_actions`` from the summary and ``verify_inventory``
    re-checks only ``unhealthy``, so a contradictory summary could otherwise pass the zero-rejection gate (Codex HOLD
    on #636 @ff7c116). Run by ``--verdict`` on every receipt before either family is judged."""
    rows = receipt.get('per_game') or []
    count = lambda key: sum(sum(r.get(key) or []) for r in rows)  # noqa: E731
    want = {'games': len(rows), 'truncated': sum(1 for r in rows if r.get('truncated')),
            'crashes': sum(1 for r in rows if r.get('crash')),
            'unhealthy': sum(1 for r in rows if not row_healthy(r)),
            'rejected_actions': count('rejected'), 'bridge_errors': count('bridge_errors'),
            'fallbacks': count('fallbacks'), 'defaults': count('defaults'),
            'candidate_wins': sum(1 for r in rows if r.get('candidate_won'))}
    have = {**{k: receipt[k] for k in TOTAL_KEYS if k in receipt},
            **({'candidate_wins': receipt['candidate']['wins']}
               if isinstance(receipt.get('candidate'), dict) and 'wins' in receipt['candidate'] else {})}
    differ = sorted(k for k in have if have[k] != want[k])
    if differ:
        raise PairingRefused(f'{name}: summary totals differ from the per-game rows in {differ} '
                             f'(summary {[have[k] for k in differ]}, rows {[want[k] for k in differ]})')
    return receipt


VERDICT_UNUSED_ROW_KEYS = ('diagnostics', 'plugin_diagnostics')


def _slim(receipt: dict) -> dict:
    """``receipt`` without the per-game bridge diagnostics, which ``_checked`` has already read and no verdict uses
    (pair, summarize, check_declared and receipt_p95 read none of them). They are ~95% of a receipt's bytes, so a
    verdict over several 60k-game receipts holds a fraction of the memory (combo-r20: 5 x ~15 GB parsed otherwise)."""
    for row in receipt.get('per_game') or []:
        for key in VERDICT_UNUSED_ROW_KEYS:
            row.pop(key, None)
    return receipt


# Gates outside the declaration's ``multiplicity`` family (combo-r20-gs: a non-inferiority arm beside a superiority
# family of three). tools/openhex/arena (pinned by src/catan_ai/hybrid_serving.DEPENDENCIES) applies one alpha
# (``analysis.alpha``) to every gate and multiplies their pass probabilities; these gates are planned and judged here,
# each on its own and at its own one-sided ``alpha``, with the arena's own ``pair`` arithmetic.
OUTSIDE_FAMILY = 'gates_outside_family'
GATE_KEYS = ('field', 'candidate', 'control', 'min_lcb', 'max_p95_ms', 'max_rejected', 'alternative', 'planning_sigma',
             'alpha')


def outside_family_gates(config: dict) -> list[dict]:
    """The declaration's ``gates_outside_family``, validated: each a gate like ``gates`` (``min_point`` optional,
    null for no point leg) plus its own one-sided ``alpha`` in (0, .05], on two distinct declared matchups."""
    gates = config.get(OUTSIDE_FAMILY) or []
    if gates and config.get('role') != DEV_ROLE:
        raise AdmissionRefused(f'{OUTSIDE_FAMILY} needs a DEV declaration')
    names = {m['name'] for m in config.get('matchups') or []}
    fields = {g.get('field') for g in config.get('gates') or []}
    for g in gates:
        missing = [k for k in GATE_KEYS if k not in g]
        if missing:
            raise AdmissionRefused(f'{OUTSIDE_FAMILY} gate {g.get("field")}: missing {missing}')
        a = g['alpha']
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not 0 < a <= .05:
            raise AdmissionRefused(f'{OUTSIDE_FAMILY} gate {g["field"]}: alpha must be in (0, .05]')
        if g['candidate'] not in names or g['control'] not in names or g['candidate'] == g['control']:
            raise AdmissionRefused(f'{OUTSIDE_FAMILY} gate {g["field"]}: candidate and control must be two '
                                   'declared matchups')
        if g['field'] in fields:
            raise AdmissionRefused(f'{OUTSIDE_FAMILY} gate {g["field"]}: duplicate field')
        fields.add(g['field'])
    return gates


def check_outside_family_power(config: dict) -> dict:
    """{field: pass probability at the gate's alternative and own alpha}; refuses any gate below ``power.power``."""
    from catan_ai.power import family_pass_probability
    gates = outside_family_gates(config)
    if not gates:
        return {}
    target = (config.get('power') or {}).get('power')
    if not isinstance(target, (int, float)):
        raise AdmissionRefused('a DEV config needs power.power')
    floor = config.get('analysis', {}).get('variance_floor', SD_FLOOR)
    seeds = config['seeds'][1]
    out = {}
    for g in gates:
        rule = {'minimum_paired_win_lift': -1.0 if g.get('min_point') is None else g['min_point'],
                'minimum_paired_lcb': g['min_lcb']}
        prob, _, threshold = family_pass_probability(g['alternative'], g['planning_sigma'], seeds, rule,
                                                     'paired_normal', 1, floor, .05 / g['alpha'])
        if prob < target:
            raise AdmissionRefused(f'underpowered: {seeds} seeds pass {OUTSIDE_FAMILY} gate {g["field"]} with '
                                   f'probability {prob:.3f} < the declared {target}')
        out[g['field']] = {'alpha': g['alpha'], 'pass_probability': round(prob, 4),
                           'point_threshold': round(threshold, 5)}
    return out


def _at_alpha(receipt: dict, alpha: float) -> dict:
    """A shallow view of ``receipt`` whose declared analysis alpha is ``alpha`` (rows shared, nothing copied)."""
    config = receipt['config']
    return {**receipt, 'config': {**config, 'analysis': {**config.get('analysis', {}), 'alpha': alpha}}}


def outside_family_verdict(config: dict, receipts: dict[str, dict]) -> dict:
    """Each outside-family gate judged on its own, exactly as ``arena.verdict`` judges a gate (eligibility, LCB,
    point, p95, rejected actions), with the LCB at the gate's own alpha. Never enters the family's 'verdict'."""
    out = {}
    for g in outside_family_gates(config):
        try:
            cand, ctrl = receipts[g['candidate']], receipts[g['control']]
        except KeyError as exc:
            raise PairingRefused(f'gate {g["field"]}: receipt {exc} missing') from exc
        p = pair(_at_alpha(cand, g['alpha']), _at_alpha(ctrl, g['alpha']))['paired']
        p95 = receipt_p95(cand)
        checks = {
            'gate_eligible': bool(p['gate_eligible']),
            'lcb': p['lcb'] > g['min_lcb'],
            'point': g.get('min_point') is None or p['point'] >= g['min_point'],
            'p95_ms': p95 is not None and p95 <= g['max_p95_ms'],
            'rejected_actions': cand['rejected_actions'] <= g['max_rejected'],
        }
        out[g['field']] = {'candidate': g['candidate'], 'control': g['control'], 'alpha': g['alpha'],
                           'point': p['point'], 'lcb': p['lcb'], 'min_lcb': g['min_lcb'], 'p95_ms': p95,
                           'rejected_actions': cand['rejected_actions'], 'checks': checks,
                           'pass': all(checks.values())}
    return out


def admit_with_tiles(config: dict) -> dict | None:
    """``admit`` after ``bind_tiles``; a declaring config's record carries ``tiles`` (and its GoodSettler seats)."""
    outside = check_outside_family_power(config)   # before any seat is built
    tiles = bind_tiles(config)
    rest, accel = admit_goodsettler_accel(config)   # first: it compares the unstripped declaration
    rest, goodsettler = admit_goodsettler(rest)
    goodsettler.update(accel)
    record = admit(rest)
    if record is not None and goodsettler:
        record['policies'].update(goodsettler)
    if tiles is not None:
        if record is None:
            raise AdmissionRefused('a tiles declaration must be a DEV config')
        record['tiles'] = tiles
    if outside:
        record['power_outside_family'] = outside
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
        print(f'arena: playing {matchup["name"]}', file=sys.stderr, flush=True)
        receipt = run_matchup(config, sha, matchup, workers=workers, shard=shard, log=log, admission=admission)
        try:
            check_goodsettler_rows(receipt)
        except PairingRefused as exc:
            print(f'refused: {exc}; the receipt is not written', file=sys.stderr)
            return 2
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
        config, _ = load_config(args.verdict[0])
        names = {g[k] for g in [*(config.get('gates') or []), *(config.get('reported') or []),
                                *(config.get(OUTSIDE_FAMILY) or [])]
                 for k in ('candidate', 'control')}
        try:
            receipts = {n: _slim(check_totals(_checked(json.loads((args.verdict[1] / f'{n}.json').read_text())), n))
                        for n in sorted(names) if (args.verdict[1] / f'{n}.json').exists()}
            result = verdict(config, receipts)
            if config.get(OUTSIDE_FAMILY):
                result[OUTSIDE_FAMILY] = outside_family_verdict(config, receipts)
        except (PairingRefused, AdmissionRefused) as exc:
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
            result = pair(*(_checked(json.loads(p.read_text())) for p in args.pair))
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
            merged_all = {name: _checked(merge([_checked(json.loads((d / name).read_text())) for d in shards]))
                          for name in names}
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
    plain, arena.run_games = arena.run_games, arena_watch.run_games
    try:
        return run(args.config, args.out, args.workers, (int(k), int(n)), args.matchup, args.quiet)
    except arena_watch.ArenaStalled as exc:
        print(exc, file=sys.stderr, flush=True)
        return 4
    finally:
        arena.run_games = plain


if __name__ == '__main__':
    sys.exit(main())
