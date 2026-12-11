"""T14 launch preflight (scripts/launch_t14.sh), run under Cython with the launch interpreter:

    scripts/cython_run.py -- $PY scripts/t14_preflight.py --config experiments/value-data-t14.json

T13's checks (``t13_preflight.check``: no model override, compensated ``csum``, the policy loads the snapshot's
parity-bound fitted checkpoint) on the declaration's effective config, plus, refusing (non-zero exit) on any:

1. ``CATAN_TILES_ACCEL`` set (``OVERRIDES``): T14 runs the float64 NumPy forward the T13 records were made with;
2. ``selected_policy`` null, not one of ``policy_options``, or ``status`` other than ``ready``
   (``direct_shards.build_effective_config``);
3. for the T12 DEV option, a loaded value net whose npz sha256 is not the one the selected arm's pin names
   (``openhex_p1et_t12.selected_pin``, #120).

On success it prints one JSON line with ``checkpoint_sha256`` for ``direct_shards.py --expect-checkpoint-sha256``.
The frozen T9 trace is checked by the launcher with ``scripts/trace_hash.py``.
"""
import argparse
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


def check(config, environ=os.environ):
    for name in OVERRIDES:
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
    return {**out, 'policy': cfg['policy']}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(check(json.loads(args.config.read_text()))))


if __name__ == '__main__':
    main()
