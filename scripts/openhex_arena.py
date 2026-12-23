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
published exclusively through ``scripts/artifact_guard.publish``, so a retry never replaces a completed one), 4 when
one game ran for 10 minutes (``ARENA STALLED`` with its seed; that arm writes no receipt).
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
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from scripts import arena_watch  # noqa: E402
from scripts.artifact_guard import publish, refuse_existing  # noqa: E402
from tools.openhex import arena  # noqa: E402
from tools.openhex.arena import (DEV_ROLE, SD_FLOOR, AdmissionRefused, PairingRefused, admit,  # noqa: E402
                                 load_config, merge, pair, receipt_p95, resolve_workers, row_healthy, run_matchup,
                                 verdict)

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
# The fast encoder-v3 VP+TO seat (scripts/vpto_perf_v3.py, #517): ``make_r16_vp_to_v3_seat``'s base and pinned v3
# stem, recomposed with the lazy picker, patched offer rows and ``forward_global_f32``. Admitted like a value-swap
# seat, but qualified on its own float64/float32 traces and attested on its own build (never the stock seat's).
FAST_V3_MODULE = 'plugin:scripts.vpto_perf_v3:'
FAST_V3_FACTORY = 'make_r16_vp_to_v3_fast_seat'
# The fast seat with #571's record planner (scripts/vpto_perf_record_priors.py): the same moves, the full u158 prior
# on every pick so search labels equal the stock seat's. Admitted exactly as the fast seat, on its own traces.
RECORD_V3_MODULE = 'plugin:scripts.vpto_perf_record_priors:'
RECORD_V3_FACTORY = 'make_r16_vp_to_v3_record_seat'
# The fast seat with the learning loop's search head as its capped re-rank prior (scripts/vpto_head_prior.py): the
# u158 nudge replaced by the pinned head on its frozen c01v trunk; menu, beam and value net unchanged. Admitted exactly
# as the fast seat, on its own traces; the head identity is sealed with its tiles identity.
HEAD_V3_MODULE = 'plugin:scripts.vpto_head_prior:'
HEAD_V3_FACTORY = 'make_r16_vp_to_v3_head_seat'
# The fast seat with the opt-in trade/expansion rules of trade-rules-gs-dev (scripts/vpto_trade_rules.py): one
# factory per cumulative rule set (A, AB, ABC); value net, menu and prior unchanged. Admitted exactly as the fast seat,
# on its own traces; the rule set is sealed in its admission identity.
TRADE_V3_MODULE = 'plugin:scripts.vpto_trade_rules:'
TRADE_V3_FACTORIES = ('make_r16_vp_to_v3_trade_a_seat', 'make_r16_vp_to_v3_trade_ab_seat',
                      'make_r16_vp_to_v3_trade_abc_seat')
# Release 20's fast seat (the c01vm stem) with the opt-in closer / denial / belief / stop8 / dc flags of the combo
# screen (scripts/r20_closer_dc.py): one factory per arm (A, B, C). Admitted exactly as the fast seat, on its own
# traces; the arm's flags are sealed in its admission identity.
CLOSER_V3_MODULE = 'plugin:scripts.r20_closer_dc:'
CLOSER_V3_FACTORIES = ('make_r20_closer_seat', 'make_r20_dc_seat', 'make_r20_closer_dc_seat', 'make_r23_seat')
# The fast seat with the c01 search head in u158's roles (scripts/vpto_head_beam.py): beam proposals and/or the re-rank
# prior, one factory per arm (vpto_head_beam.ARMS); the full-replacement arms never load u158. Admitted exactly as the
# fast seat, on its own traces; the arm, scales and head identity are sealed in its admission identity.
HEAD_BEAM_MODULE = 'plugin:scripts.vpto_head_beam:'
HEAD_BEAM_FACTORIES = ('make_r20_head_full_cal_seat', 'make_r20_head_full_raw_seat', 'make_r20_head_noprior_seat',
                       'make_r20_head_prior_cal_seat')
# Release 22 or 23 with look-ahead on its close plans (scripts/lookahead.py): qualified on its own traces; its settings,
# fast network and compiled library are sealed in its admission identity. {factory: closer/dc arm of the release}
LOOK_MODULE, LOOK_FACTORIES = 'plugin:scripts.lookahead:', {'make_r22_look_seat': 'C', 'make_r23_look_seat': 'R23'}
FAST_SEATS = {FAST_V3_MODULE: FAST_V3_FACTORY, RECORD_V3_MODULE: RECORD_V3_FACTORY, HEAD_V3_MODULE: HEAD_V3_FACTORY,
              TRADE_V3_MODULE: TRADE_V3_FACTORIES, HEAD_BEAM_MODULE: HEAD_BEAM_FACTORIES,
              CLOSER_V3_MODULE: CLOSER_V3_FACTORIES, LOOK_MODULE: tuple(LOOK_FACTORIES)}


def _fast_v3(spec: str) -> bool:
    return any(spec.startswith(module) for module in FAST_SEATS)


def _record_v3(spec: str) -> bool:
    return spec.startswith(RECORD_V3_MODULE)


def _head_v3(spec: str) -> bool:
    return spec.startswith(HEAD_V3_MODULE)


def _head_beam(spec: str) -> tuple[str, str] | None:
    """(beam, prior) of a head-beam fast seat spec; None for any other spec."""
    if not spec.startswith(HEAD_BEAM_MODULE):
        return None
    from scripts.vpto_head_beam import ARMS
    factory = spec[len(HEAD_BEAM_MODULE):].partition(':')[0]
    if factory not in ARMS:
        raise AdmissionRefused(f'{spec}: unknown head-beam seat')
    return ARMS[factory]


def _trade_rules(spec: str) -> str | None:
    """The rule set ('A', 'AB', 'ABC') of a trade-rules fast seat spec; None for any other spec."""
    if not spec.startswith(TRADE_V3_MODULE):
        return None
    from scripts.vpto_trade_rules import FACTORIES
    factory = spec[len(TRADE_V3_MODULE):].partition(':')[0]
    if factory not in FACTORIES:
        raise AdmissionRefused(f'{spec}: unknown trade-rules seat')
    return FACTORIES[factory]


def _closer_arm(spec: str) -> str | None:
    """The arm ('A', 'B', 'C') of a closer/dc fast seat spec; None for any other spec."""
    if not spec.startswith(CLOSER_V3_MODULE):
        return None
    from scripts.r20_closer_dc import FACTORIES
    factory = spec[len(CLOSER_V3_MODULE):].partition(':')[0]
    if factory not in FACTORIES:
        raise AdmissionRefused(f'{spec}: unknown closer/dc seat')
    return FACTORIES[factory]


def _look(spec: str) -> str | None:
    """The closer/dc arm of the release a look-ahead seat is built on; None for any other spec."""
    if not spec.startswith(LOOK_MODULE):
        return None
    factory = spec[len(LOOK_MODULE):].partition(':')[0]
    if factory not in LOOK_FACTORIES:
        raise AdmissionRefused(f'{spec}: unknown look-ahead seat')
    return LOOK_FACTORIES[factory]


def _swap_seat(spec: str) -> tuple[str, str] | None:
    """(value stem, base policy) of a value-swap (or fast v3) plugin seat spec; None for any other spec."""
    if _fast_v3(spec):
        from scripts.value_swap_seat import FACTORY_BASES, PINS_V3
        module = next(m for m in FAST_SEATS if spec.startswith(m))
        factory, _, stem = spec[len(module):].partition(':')
        allowed = FAST_SEATS[module]
        if (factory != allowed if isinstance(allowed, str) else factory not in allowed) or stem not in PINS_V3:
            raise AdmissionRefused(f'{spec}: unknown fast v3 seat')
        if module == CLOSER_V3_MODULE:
            from scripts.r20_closer_dc import SEAT_STEMS
            allowed = SEAT_STEMS[_closer_arm(spec)]
            if stem not in allowed:
                raise AdmissionRefused(f'{spec}: this closer/dc arm serves {allowed} only')
        if _look(spec):
            from scripts.lookahead import STEM
            if stem != STEM:
                raise AdmissionRefused(f'{spec}: the look-ahead seat serves {STEM} only')
        return stem, FACTORY_BASES['make_r16_vp_to_v3_seat']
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
    if swap and _look(policy):
        import random
        from scripts.lookahead import make_look_planner
        return make_look_planner(swap[0], random.Random(0), arm=_look(policy))   # fast attestation first
    if swap and _head_beam(policy):
        import random
        from scripts.vpto_head_beam import make_head_beam_planner
        beam, prior = _head_beam(policy)
        return make_head_beam_planner(swap[0], random.Random(0), beam=beam, prior=prior)   # fast attestation first
    if swap and _closer_arm(policy):
        import random
        from scripts.r20_closer_dc import make_closer_planner
        return make_closer_planner(swap[0], random.Random(0), arm=_closer_arm(policy))   # fast attestation first
    if swap and _trade_rules(policy):
        import random
        from scripts.vpto_trade_rules import make_trade_planner
        return make_trade_planner(swap[0], random.Random(0), rules=_trade_rules(policy))   # fast attestation first
    if swap and _head_v3(policy):
        import random
        from scripts.vpto_head_prior import make_head_planner
        return make_head_planner(swap[0], random.Random(0))   # the fast planner's attestation, then the head class
    if swap and _record_v3(policy):
        import random
        from scripts.vpto_perf_record_priors import make_record_planner
        return make_record_planner(swap[0], random.Random(0))   # the fast planner's attestation, then the record class
    if swap and _fast_v3(policy):
        import random
        from scripts.vpto_perf_v3 import make_fast_planner
        return make_fast_planner(swap[0], random.Random(0))   # attests under the bound dtype, global kernel bound
    if swap:
        import random
        from scripts.value_swap_seat import make_planner
        return make_planner(swap[0], random.Random(0), base=swap[1])   # attests under the bound dtype
    from catan_ai.bots import make_policy
    return attest(make_policy(policy, 0))


def _traces(policy: str, seed: int, games: int, dtype: str) -> list[str]:
    swap = _swap_seat(policy)
    if swap and _look(policy):
        from scripts.lookahead import traces as look_traces
        return look_traces(swap[0], seed, games, dtype, _look(policy))
    if swap and _head_beam(policy):
        from scripts.vpto_head_beam import traces as head_beam_traces
        return head_beam_traces(swap[0], seed, games, dtype, *_head_beam(policy))
    if swap and _closer_arm(policy):
        from scripts.r20_closer_dc import traces as closer_traces
        return closer_traces(swap[0], seed, games, dtype, _closer_arm(policy))
    if swap and _trade_rules(policy):
        from scripts.vpto_trade_rules import traces as trade_traces
        return trade_traces(swap[0], seed, games, dtype, _trade_rules(policy))
    if swap and _head_v3(policy):
        from scripts.vpto_head_prior import traces as head_traces
        return head_traces(swap[0], seed, games, dtype)
    if swap and _record_v3(policy):
        from scripts.vpto_perf_record_priors import traces as record_traces
        return record_traces(swap[0], seed, games, dtype)
    if swap and _fast_v3(policy):
        from scripts.vpto_perf_v3 import traces as fast_traces
        return fast_traces(swap[0], seed, games, dtype)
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


def _accel_binary_v3(seats: list[str]) -> dict:
    """The verified encoder-v3 kernel identity when a seat serves an encoder-v3 net (``value_swap_seat.PINS_V3``)."""
    stems = [swap[0] for swap in map(_swap_seat, seats) if swap]
    from scripts.value_swap_seat import PINS_V3, native_kernel_v3
    if not any(stem in PINS_V3 for stem in stems):
        return {}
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


def near_tie(policy: str, seed: int, tolerance: float) -> dict:
    """The first-divergence near-tie record of a fast v3 seat (``tiles_near_tie.near_tie``) on qualification ``seed``."""
    from scripts.tiles_near_tie import near_tie as probe
    if _head_v3(policy):
        from scripts.vpto_head_prior import make_head_planner
        return probe(_swap_seat(policy)[0], seed, tolerance, make=make_head_planner)
    if _look(policy):
        raise AdmissionRefused('the look-ahead seat takes no near-tie opt-in')
    if _head_beam(policy):
        import functools
        from scripts.vpto_head_beam import make_head_beam_planner
        beam, prior = _head_beam(policy)
        return probe(_swap_seat(policy)[0], seed, tolerance,
                     make=functools.partial(make_head_beam_planner, beam=beam, prior=prior))
    if _closer_arm(policy):
        import functools
        from scripts.r20_closer_dc import make_closer_planner
        return probe(_swap_seat(policy)[0], seed, tolerance,
                     make=functools.partial(make_closer_planner, arm=_closer_arm(policy)))
    if _trade_rules(policy):
        import functools
        from scripts.vpto_trade_rules import make_trade_planner
        return probe(_swap_seat(policy)[0], seed, tolerance,
                     make=functools.partial(make_trade_planner, rules=_trade_rules(policy)))
    return probe(_swap_seat(policy)[0], seed, tolerance)


def bind_tiles(config: dict, environ=os.environ, trace=_traces) -> dict | None:
    """The declared tiles precision, applied before admission and inherited by every spawned worker.

    A config without ``tiles_dtype`` / ``tiles_accel`` / ``tiles_qualification`` is unchanged: ``ENV`` is cleared and
    every policy loads float64 as before (None). A declaring DEV config must declare all three (float32, true,
    {seed, games}) and run with ``CATAN_TILES_ACCEL=1``. Its matched control runs first: for every ``ours`` policy,
    ``games`` seeded self-play action traces (scripts/t14_preflight.traces) float64 NumPy vs float32 Accelerate must be
    identical. Then ``ENV`` is set, so ``catan_ai.bots.make_policy`` builds each seat float32 and refuses unless the
    T12s and P1 nets attest float32 + Accelerate (in admission and in each worker). The record is sealed into every
    receipt as ``admission.tiles``. Value-swap plugin seats (``SWAP_MODULE``) and the fast v3 seat (``FAST_V3_MODULE``)
    are qualified and attested the same way, keyed by their seat spec. A declaration may opt in to accepting rounding
    near-ties of the fast v3 seat (``tiles_qualification.near_tie``, ``_near_tie_policy``): a differing seed passes only
    when ``tiles_near_tie.near_tie`` accepts its first divergence and at most ``max_games`` seeds differ; every probe
    record is sealed in the qualification. Without the opt-in any differing seed refuses."""
    from catan_ai.arena_tiles import ENV, identity
    environ.pop(ENV, None)
    # Direct timing probes have their own paired replay checks. They cannot stand in for a qualified screen.
    for matchup in config.get('matchups', ()):
        for spec in [matchup.get('candidate'), *matchup.get('opponents', ())]:
            if isinstance(spec, str) and spec.split(':', 3)[:3] == ['plugin', 'scripts.vpto_perf', 'make']:
                raise AdmissionRefused(f'{spec}: benchmark-only seat, no arena Tiles qualification')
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
    seats = _ours_policies(config) + _swap_seats(config)
    binary.update(_accel_binary_v3(seats))
    tolerance, cap = _near_tie_policy(q, games)
    qualification = {}
    for policy in seats:
        control, candidate = trace(policy, seed, games, 'float64'), trace(policy, seed, games, 'float32')
        differ = [seed + i for i, (a, b) in enumerate(zip(control, candidate, strict=True)) if a != b]
        qualification[policy] = {'seed': seed, 'games': games, 'differing_seeds': differ, 'pass': not differ,
                                 'float64_sha256': hashlib.sha256(''.join(control).encode()).hexdigest(),
                                 'float32_sha256': hashlib.sha256(''.join(candidate).encode()).hexdigest()}
        if differ and cap:
            ties = [near_tie(policy, s, tolerance) for s in differ] if _fast_v3(policy) and len(differ) <= cap else []
            qualification[policy]['near_ties'] = ties
            if ties and len(ties) == len(differ) and all(t['accepted'] for t in ties):
                qualification[policy]['pass'] = True
                print(json.dumps({policy: qualification[policy]}), file=sys.stderr)   # accepted near-ties, sealed
                continue
        if not qualification[policy]['pass']:
            print(json.dumps({policy: qualification[policy]}), file=sys.stderr)   # a failed bar is a result
            raise AdmissionRefused(f'{policy}: float32 Accelerate traces differ from float64 on seeds {differ}')
    environ[ENV] = 'float32'
    identities = {}
    for policy in seats:
        try:
            bot = _attested(policy)
            identities[policy] = identity(bot)
            if _head_v3(policy):
                identities[policy]['search_head_prior'] = dict(bot.search_head.identity)
            if _trade_rules(policy):
                identities[policy]['trade_rules'] = bot.admission_identity()['trade_rules']
            if _head_beam(policy):
                identities[policy]['head_beam'] = bot.admission_identity()['head_beam']
            if _closer_arm(policy):
                identities[policy]['closer_dc'] = bot.admission_identity()['closer_dc']
            if _look(policy):
                identities[policy].update({k: bot.admission_identity()[k] for k in ('closer_dc', 'lookahead')})
            if hasattr(bot, 'turn_net_identity'):   # Release 23's second value net is attested and sealed as well
                identities[policy]['two_nets'] = bot.admission_identity()['two_nets']
                identities[policy]['turn_net'] = bot.turn_net_identity()
        except ValueError as exc:
            environ.pop(ENV, None)
            raise AdmissionRefused(f'{policy if _swap_seat(policy) else "ours:" + policy}: {exc}') from exc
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


SCRATCH_SEAT = 'plugin:tools.openhex.scratch_opponent:make:'


def admit_scratch(config: dict) -> tuple[dict, dict]:
    """(the config without the from-scratch opponents, {spec: sealed policy}), as ``admit_goodsettler``: an opponent only,
    in a DEV measurement only, and only the pinned network, seat code and build (``tools/openhex/scratch_opponent.py``)."""
    specs = {spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]}
    seats = sorted(s for s in specs if s.startswith(SCRATCH_SEAT))
    if not seats:
        return config, {}
    if MEASUREMENT not in config or any(m['candidate'] in seats for m in config['matchups']):
        raise AdmissionRefused('a from-scratch seat is admitted only as an opponent in a measurement')
    from tools.openhex.scratch_opponent import identity
    try:
        sealed = {s: {'scratch': identity(s[len(SCRATCH_SEAT):])} for s in seats}
    except (OSError, ValueError) as exc:
        raise AdmissionRefused(str(exc)) from exc
    rest = dict(config, matchups=[dict(m, opponents=[o for o in m['opponents'] if o not in seats])
                                  for m in config['matchups']])
    return rest, sealed


# A DEV run that only measures: ``measurement: {effect, sigma, power}`` instead of gates. Everything else is checked as for a
# screen (artifacts, precision, identities, seeds). It can never be read by ``--verdict``.
MEASUREMENT = 'measurement'


def measurement_admission(config: dict) -> dict:
    """``config`` as ``arena.admit`` can take it. That function insists on a powered gate and is pinned, so it gets a gate that
    decides nothing (an effect of a whole win); ``admit_with_tiles`` then seals the measurement's own numbers in its place."""
    block = config[MEASUREMENT]
    if any(config.get(k) for k in ('gates', OUTSIDE_FAMILY, 'reported', 'power', 'control_bank')):
        raise AdmissionRefused('a measurement declares no gates, reported pairs, power or control bank')
    if config.get('role') != DEV_ROLE or not isinstance(block, dict) or not all(
            isinstance(block.get(k), float) and 0 < block[k] < 1 for k in ('effect', 'sigma', 'power')):
        raise AdmissionRefused('a measurement is a DEV config with effect, sigma and power, each between 0 and 1')
    names = [m['name'] for m in config['matchups']]
    if len(names) < 2:
        raise AdmissionRefused('a measurement compares at least two matchups')
    return dict(config, power={'power': .8}, gates=[{
        'field': 'not-a-gate', 'candidate': names[0], 'control': names[1], 'min_lcb': 0.0, 'min_point': None,
        'max_p95_ms': 1e9, 'max_rejected': 0, 'alternative': 1.0, 'planning_sigma': .5}])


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
    if gates and 'control_bank' in config:
        raise AdmissionRefused(f'{OUTSIDE_FAMILY} is not supported with a control bank')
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
    rest, scratch = admit_scratch(rest)
    goodsettler.update(scratch)
    if MEASUREMENT in config:
        record = admit(measurement_admission(rest))
        record['power'] = {MEASUREMENT: dict(config[MEASUREMENT])}
    else:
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


def catanrl_poll_summary(rows: list[dict], summary=arena.external_poll_summary) -> dict:
    """``arena.external_poll_summary`` over the catanrl seats only. The pinned function reads every plugin seat of a table with
    catanrl in it and fails on one that reports no poll times (GoodSettler, the from-scratch bot), after all its games."""
    return summary([{'plugin_diagnostics': {k: d for k, d in (r.get('plugin_diagnostics') or {}).items() if 'poll_ms' in d}}
                    for r in rows])


def _dispatch(parser, args) -> int:
    if args.admit_only:
        return admit_only(args.admit_only)
    if args.verdict:
        if args.out:
            refuse_existing(args.out)
        config, config_sha = load_config(args.verdict[0])
        if MEASUREMENT in config:
            print('verdict refused: a measurement has no gate (read it with scripts/second_table.py)', file=sys.stderr)
            return 2
        names = {g[k] for g in [*(config.get('gates') or []), *(config.get('reported') or []),
                                *(config.get(OUTSIDE_FAMILY) or [])]
                 for k in ('candidate', 'control')}
        try:
            receipts = {n: _slim(check_totals(_checked(json.loads((args.verdict[1] / f'{n}.json').read_text())), n))
                        for n in sorted(names) if (args.verdict[1] / f'{n}.json').exists()}
            result = (banked_verdict(config, config_sha, args.verdict[1], receipts) if 'control_bank' in config
                      else verdict(config, receipts))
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
        names = sorted({p.name for d in shards for p in d.glob('*.json')
                        if p.name != 'summary.json' and not p.name.endswith('.canary.json')})
        canaries = sorted(p for d in shards for p in d.glob('*.canary.json'))
        refuse_existing(*(out / name for name in names), *(out / p.name for p in canaries))
        if len({p.name for p in canaries}) != len(canaries):
            print('merge refused: a canary receipt in more than one shard', file=sys.stderr)
            return 2
        try:
            merged_all = {name: _checked(merge([_checked(json.loads((d / name).read_text())) for d in shards]))
                          for name in names}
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
    plain, arena.run_games = arena.run_games, arena_watch.run_games   # every arm and the canary replay
    polls, arena.external_poll_summary = arena.external_poll_summary, catanrl_poll_summary
    try:
        return run(args.config, args.out, args.workers, (int(k), int(n)), args.matchup, args.quiet)
    except arena_watch.ArenaStalled as exc:
        print(exc, file=sys.stderr, flush=True)
        return 4
    finally:
        arena.run_games, arena.external_poll_summary = plain, polls


if __name__ == '__main__':
    sys.exit(main())
