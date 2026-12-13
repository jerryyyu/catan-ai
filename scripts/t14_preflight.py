"""T14 launch preflight (scripts/launch_t14.sh), run under Cython with the launch interpreter:

    scripts/cython_run.py -- $PY scripts/t14_preflight.py --config experiments/value-data-t14.json

T13's checks (``t13_preflight.check``: no model override, compensated ``csum``, the policy loads the snapshot's
parity-bound fitted checkpoint) on the declaration's effective config, plus, refusing (non-zero exit) on any:

1. ``CATAN_TILES_ACCEL`` set (``OVERRIDES``): T14 runs the float64 NumPy forward the T13 records were made with;
2. ``selected_policy`` null, not one of ``policy_options``, or ``status`` other than ``ready``
   (``direct_shards.build_effective_config``);
3. for the T12 DEV option, a loaded value net whose npz sha256 is not the one the selected arm's pin names
   (``openhex_p1et_t12.selected_pin``, #120).

A declaration with ``tiles_accel: true`` (T14b, experiments/value-data-t14b.json; Codex HOLD on #397) is the opposite
case: it declares ``tiles_dtype: float32`` and refuses unless ``CATAN_TILES_ACCEL=1`` is set and the loaded policy's
actions net (t12s) and setup net (P1) both run float32 on the verified Accelerate kernel (``trace_hash.float32_identity``),
reporting that identity and the kernel binary's sha256 (also what DONE.json provenance records as
``source_files()['tiles_binary']``). T14 and T14a (no ``tiles_accel``) keep refusing the flag.

``--qualify N`` (T14b's declared matched-control step, before any game of the set): N seeded self-play games of the
policy from the declaration's ``qualification.seed`` on float64 NumPy and again on float32 Accelerate; refuses
(exit 1) unless every per-game action trace is identical. Trace games are not data and are never written as rows.

On success it prints one JSON line with ``checkpoint_sha256`` for ``direct_shards.py --expect-checkpoint-sha256``.
The frozen T9 trace is checked by the launcher with ``scripts/trace_hash.py``.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import t13_preflight  # noqa: E402

OVERRIDES = t13_preflight.MODEL_OVERRIDES + ('CATAN_TILES_ACCEL',)
ROW9_TRACE = t13_preflight.ROW9_TRACE
T12DEV_POLICY = 'planner_pv2_tiles_p1et_t12dev_explore'


ACCEL_IDENTITY = {'tiles_dtype': 'float32', 'tiles_kernel': 'accelerate',
                  'setup_dtype': 'float32', 'setup_kernel': 'accelerate'}


def accel_declared(config):
    """True for a float32 Accelerate declaration (T14b); refuses a half-declared one."""
    accel = config.get('tiles_accel', False) is True
    if accel != (config.get('tiles_dtype') == 'float32'):
        raise SystemExit('refusing: tiles_accel true and tiles_dtype float32 are declared together or not at all')
    return accel


def accel_identity(policy):
    """The loaded policy's float32 identity and the verified Accelerate binary; refuses anything else."""
    from catan_ai.bots import make_policy
    from catan_ai.experiments import source_files
    from catan_ai.tiles_value import native_accel_binary, use_tiles_dtype
    from trace_hash import float32_identity
    with use_tiles_dtype('float32'):
        bot = make_policy(policy, 0)
    found = float32_identity(bot)
    if found != ACCEL_IDENTITY:
        raise SystemExit(f'refusing: loaded nets run {found}, not {ACCEL_IDENTITY}')
    binary = native_accel_binary()
    if binary is None:
        raise SystemExit('refusing: the verified Accelerate kernel is not active')
    digest = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
    if source_files().get('tiles_binary') != digest:
        raise SystemExit('refusing: provenance would not record the loaded Accelerate binary')
    return {'float32_identity': found, 'tiles_binary': Path(binary).name, 'tiles_binary_sha256': digest}


def check(config, environ=os.environ):
    accel = accel_declared(config)
    for name in OVERRIDES:
        if accel and name == 'CATAN_TILES_ACCEL':
            if environ.get(name) != '1':
                raise SystemExit('refusing: this declaration runs float32 on Accelerate; CATAN_TILES_ACCEL=1 is not set')
            continue
        if environ.get(name):
            raise SystemExit(f'refusing: {name}={environ[name]} is set; T14 runs only the snapshot-bound checkpoint '
                             'and the float64 forward')
    import direct_shards
    try:
        cfg = direct_shards.build_effective_config(config)
    except ValueError as exc:
        raise SystemExit(f'refusing: {exc}') from None
    out = t13_preflight.check(cfg, environ=environ)
    if cfg['policy'] == T12DEV_POLICY:
        from catan_ai.openhex_p1et_t12 import ARM_ENV, selected_pin  # #120
        pin = selected_pin(environ.get(ARM_ENV))
        if out['bot_identity'].get('value_net_sha256') != pin['npz_sha256']:
            raise SystemExit(f'refusing: loaded value net {out["bot_identity"].get("value_net_sha256")} is not the '
                             f'pinned {pin["arm"]} npz {pin["npz_sha256"]}')
        out['t12_pin'] = pin
    if accel:
        if out['bot_identity'].get('tiles_dtype') != 'float32':
            raise SystemExit(f'refusing: direct_shards would record tiles_dtype {out["bot_identity"].get("tiles_dtype")}')
        out.update(accel_identity(cfg['policy']))
    return {**out, 'policy': cfg['policy']}


def traces(policy, seed, games, dtype):
    """Per-game action-trace sha256 of ``games`` seeded self-play games (trace_hash.py's digest)."""
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tiles_value import use_tiles_dtype
    out = []
    for s in range(seed, seed + games):
        game = Game.new([f'{policy}-{i}' for i in range(4)], s)
        with use_tiles_dtype(dtype):
            bots = [make_policy(policy, s * 17 + i + 1) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        out.append(digest.hexdigest())
    return out


def qualify(config, games, environ=os.environ, trace=traces):
    """T14b's matched control: float64 NumPy vs float32 Accelerate traces on the same seeds; refuses on any diff."""
    if not accel_declared(config):
        raise SystemExit('refusing: --qualify is for a tiles_accel declaration')
    if environ.get('CATAN_TILES_ACCEL') != '1':
        raise SystemExit('refusing: this declaration runs float32 on Accelerate; CATAN_TILES_ACCEL=1 is not set')
    import direct_shards
    policy, seed = direct_shards.build_effective_config(config)['policy'], config['qualification']['seed']
    control, candidate = trace(policy, seed, games, 'float64'), trace(policy, seed, games, 'float32')
    differ = [seed + i for i, (a, b) in enumerate(zip(control, candidate, strict=True)) if a != b]
    out = {'policy': policy, 'seed': seed, 'games': games, 'differing_seeds': differ, 'pass': not differ,
           'float64_sha256': hashlib.sha256(''.join(control).encode()).hexdigest(),
           'float32_sha256': hashlib.sha256(''.join(candidate).encode()).hexdigest()}
    if differ:
        print(json.dumps(out), file=sys.stderr)  # the failed bar is a result: it reaches the launch log
        raise SystemExit(f'refusing: float32 Accelerate traces differ from float64 on seeds {differ}')
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--qualify', type=int, default=None, metavar='N',
                        help='matched control: N float64 vs float32 Accelerate self-play traces (tiles_accel only)')
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if args.qualify is not None:
        out = check(config)
        out['qualification'] = qualify(config, args.qualify)
        print(json.dumps(out))
        return
    print(json.dumps(check(config)))


if __name__ == '__main__':
    main()
