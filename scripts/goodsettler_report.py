"""Verify complete, rotated GoodSettler receipts and isolate this plugin's latency."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.openhex.arena import load_config, percentile, seat_assignment, verify_inventory  # noqa: E402


def check(config_path, directory):
    cfg, digest = load_config(config_path)
    result = {}
    for matchup in cfg['matchups']:
        name, spec = matchup['name'], matchup['candidate']
        receipt = json.loads((directory / (name + '.json')).read_text())
        if (receipt['config_sha256'] != digest or receipt['config'] != cfg or receipt['source']['dirty']
                or receipt['matchup'] != matchup or receipt['engine_backend'] != 'cython'
                or not spec.startswith('plugin:tools.openhex.goodsettler:make')):
            raise ValueError(f'{name}: unexpected config or producer')
        rows = verify_inventory(receipt, name)
        if len(rows) != 64 or cfg['seeds'][1] != 16:
            raise ValueError(f'{name}: need all 16 seeds and four rotations')
        times, filtered = [], 0
        for r in rows:
            expected = seat_assignment([spec, *matchup['opponents']], r['rotation'])
            if (r['seats'] != expected or r['winner_position'] is None or not r['healthy'] or r['truncated']
                    or r['crash'] or any(r['rejected'] + r['bridge_errors'])):
                raise ValueError(f"{name}: bad game at {r['seed']} rotation {r['rotation']}")
            for i, seat in enumerate(expected):
                if seat != spec:
                    continue
                p = r['plugin_diagnostics'][str(i)]
                if not p['actions'] or p['actions'] != p['decisions'] or p['actions'] != len(p['poll_ms']):
                    raise ValueError('missing decision times')
                times.extend(p['poll_ms'])
                filtered += p['native_fallbacks']
        result[name] = dict(games=len(rows), actions=sum(r['actions'] for r in rows), decisions=len(times),
                            filtered=filtered, p50_ms=percentile(times, .5), p95_ms=percentile(times, .95))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=Path)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.config, args.directory), indent=2))
