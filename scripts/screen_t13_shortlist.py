"""Run and seal the frozen graph policy-only OpenHex comparison through Cython."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from screen_t13_graph import _write, strength_verdict
from train_value_v2 import file_sha256
from catan_ai.engine import BACKEND
from catan_ai.t13_shortlist import GRAPH_SHA256
from tools.openhex.arena import load_config, source_revision


CONFIG = Path('experiments/unified-t13-shortlist-dev-v1.json')
WALL_LIMIT = 90 * 60


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config, digest = load_config(CONFIG)
    source = source_revision()
    if BACKEND != 'cython' or not source['head'] or source['dirty']:
        raise SystemExit('screen requires a clean committed Cython checkout')
    if config['graph_checkpoint_sha256'] != GRAPH_SHA256 or file_sha256(args.model) != GRAPH_SHA256:
        raise SystemExit('graph weights differ from the predeclared pin')
    if args.out.exists():
        raise SystemExit(f'output path already exists: {args.out}')

    env = dict(os.environ, CATAN_UNIFIED_T13_MODEL=str(args.model.resolve()), CATAN_UNIFIED_T13_SHA256=GRAPH_SHA256)
    cmd = [sys.executable, 'scripts/openhex_arena.py', '--config', str(CONFIG), '--out', str(args.out),
           '--workers', str(config['workers']), '--quiet']
    with subprocess.Popen(cmd, env=env, start_new_session=True) as arena:
        try:
            status = arena.wait(timeout=WALL_LIMIT)
        except subprocess.TimeoutExpired:
            os.killpg(arena.pid, signal.SIGTERM)
            arena.wait()
            raise SystemExit('screen exceeded the declared 90 minute limit') from None
    if status not in (0, 1):
        raise SystemExit(status)

    receipts = {}
    for matchup in config['matchups']:
        name = matchup['name']
        path = args.out / f'{name}.json'
        receipt = json.loads(path.read_text())
        if receipt['config_sha256'] != digest or receipt['source'] != source or receipt['engine_backend'] != 'cython':
            raise SystemExit(f'{name}: unexpected run identity')
        pin = receipt['admission']['policies']['ours:planner_t13_shortlist_graph']['shortlist_graph']
        if pin['sha256'] != GRAPH_SHA256:
            raise SystemExit(f'{name}: unexpected admitted graph checkpoint')
        receipts[name] = receipt
    final = strength_verdict(config, receipts)
    final['receipt_sha256'] = {name: file_sha256(args.out / f'{name}.json') for name in receipts}
    _write(args.out / 'verdict.json', final)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == '__main__':
    main()
