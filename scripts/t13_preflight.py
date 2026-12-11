"""T13 launch preflight (scripts/launch_t13.sh), run under Cython with the launch interpreter:

    scripts/cython_run.py -- $PY scripts/t13_preflight.py --config experiments/value-data-t13.json

Refuses (non-zero exit) unless, in this process and on this interpreter:

1. no model override is set (``MODEL_OVERRIDES``; Codex HOLD @29321b5 P1: ``cython_run.py`` passes an explicit
   ``CATAN_PARAMETER_MODEL`` through, so workers would seal a different economic checkpoint's games);
2. ``catan_ai.numeric.csum`` (#111 f1c9170) gives the compensated 3.14 result on this interpreter, the float
   behaviour the T9 decisions rely on (Codex HOLD @29321b5 P2: before csum, Python 3.11 took a different discard at
   seed 2690003);
3. the policy loads the snapshot's parity-bound fitted checkpoint: under Cython the local
   ``planner_parameter.cython.json`` written by ``bind_cython_checkpoint.py``, whose weights equal the committed
   ``planner_parameter.json``; the economic checkpoint sha256 the bots load must be that file's sha256.

On success it prints one JSON line with ``checkpoint_sha256``, which the launcher passes to
``direct_shards.py --expect-checkpoint-sha256`` (recorded in DONE.json provenance). The frozen T9 trace is checked
separately by the launcher with ``scripts/trace_hash.py``.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from catan_ai.numeric import csum

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
MODEL_OVERRIDES = ('CATAN_PARAMETER_MODEL', 'CATAN_MODEL_PATH')
ROW9_TRACE = '6eae37ea1ed0312d164fc3c5df72a7c511dd319506c437426bda69cfe5b19bdf'  # trace_hash.py T9 2690000 x16


def check(config, environ=os.environ):
    for name in MODEL_OVERRIDES:
        if environ.get(name):
            raise SystemExit(f'refusing: {name}={environ[name]} is set; T13 runs only the snapshot-bound checkpoint')
    if csum([1e16, 1.0, -1e16]) != 1.0:
        raise SystemExit(f'refusing: catan_ai.numeric.csum is not compensated on Python {sys.version.split()[0]}')
    from catan_ai.engine import BACKEND
    from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT
    from catan_ai.parameter_planner import SERVED_CHECKPOINT
    import direct_shards
    bound = CYTHON_PARAMETER_CHECKPOINT if BACKEND == 'cython' else SERVED_CHECKPOINT
    if not bound.exists():
        raise SystemExit(f'refusing: no parity-bound checkpoint at {bound}')
    raw = bound.read_bytes()
    if json.loads(raw)['weights'] != json.loads(SERVED_CHECKPOINT.read_text())['weights']:
        raise SystemExit(f'refusing: {bound.name} weights differ from the committed served checkpoint')
    want = hashlib.sha256(raw).hexdigest()
    identity = direct_shards._bot_identity(config['policy'], config.get('tiles_dtype'))
    if identity.get('checkpoint_sha256') != want:
        raise SystemExit(f'refusing: the policy loads economic checkpoint {identity.get("checkpoint_sha256")}, '
                         f'not the parity-bound {bound.name} {want}')
    return {'backend': BACKEND, 'python': sys.version.split()[0], 'checkpoint': bound.name,
            'checkpoint_sha256': want, 'bot_identity': identity}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(check(json.loads(args.config.read_text()))))


if __name__ == '__main__':
    main()
