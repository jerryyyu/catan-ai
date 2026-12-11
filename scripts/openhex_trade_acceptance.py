"""Fit P(a domestic offer executes) per offer shape from the OpenHex 4p replay archive (read-only).

The table feeds the T switch of ``catan_ai.openhex_tuned`` (``experiments/openhex-trade-acceptance.json``).

Recipe (fixed before the fit was looked at):

* games: ``scripts/openhex_replay_rows.select`` with the OH1 declaration (``experiments/openhex-rows-v1.json``:
  4p, the ladder config, completed, replay present), train and test splits together (this is a prior for a
  planner, not a held-out evaluation); the selection's size and id hash are recorded;
* offers: every ``tradeProposed`` event without ``counterTo`` (counter-offers are not proposals by the
  current player); it executed if a ``tradeExecuted`` event carries its ``tradeId``;
* shape: the offering counts sorted high to low, ``:``, the requesting counts (``2:1`` = two cards of one
  resource for one card; ``1+1:1`` = one each of two resources for one card);
* cell ``(shape, requested resource)`` for one-card requests: a Beta-binomial posterior mean shrunk to its
  shape's pooled rate with ``PRIOR_STRENGTH`` virtual offers; the planner reads the cell, else the shape, else
  ``other``. Wilson 95% intervals are reported for each shape.

    python3 scripts/openhex_trade_acceptance.py --archive <openhex-archive> --out experiments/openhex-trade-acceptance.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))

from openhex_replay_rows import select  # noqa: E402

PRIOR_STRENGTH = 20
SELECTION_CONFIG = ROOT / 'experiments' / 'openhex-rows-v1.json'
RESOURCE = {'brick': 'brick', 'wood': 'lumber', 'sheep': 'wool', 'wheat': 'grain', 'ore': 'ore'}  # OpenHex -> engine
MIN_SHAPE_OFFERS = 50   # a shape with fewer offers is pooled into 'other'


def shape_of(offering: dict, requesting: dict) -> str:
    give = sorted((int(n) for n in offering.values() if n), reverse=True)
    get = sorted((int(n) for n in requesting.values() if n), reverse=True)
    return '+'.join(map(str, give)) + ':' + '+'.join(map(str, get))


def offers_of(replay: dict):
    """(proposer color, shape, requested engine resource or None, executed) per non-counter proposal."""
    executed = {e['tradeId'] for e in replay['events'] if e['type'] == 'tradeExecuted'}
    for e in replay['events']:
        if e['type'] != 'tradeProposed' or e.get('counterTo') is not None:
            continue
        req = [r for r, n in e['requesting'].items() if n]
        get = RESOURCE.get(req[0]) if len(req) == 1 and int(e['requesting'][req[0]]) == 1 else None
        yield e['player'], shape_of(e['offering'], e['requesting']), get, e['tradeId'] in executed


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** .5 / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def fit(archive: Path) -> dict:
    cfg = json.loads(SELECTION_CONFIG.read_text())
    sel = select(archive, cfg)
    shapes, cells, bots = Counter(), Counter(), Counter()
    shape_hits, cell_hits, bot_hits = Counter(), Counter(), Counter()
    games = 0
    for gid in sel['ids']:
        replay = json.loads((archive / 'replays' / f'{gid}.json').read_bytes())
        names = {p['color']: p.get('name') for p in replay.get('players') or []}
        games += 1
        for color, shape, get, done in offers_of(replay):
            shapes[shape] += 1
            shape_hits[shape] += done
            bot = names.get(color) or '?'
            bots[bot] += 1
            bot_hits[bot] += done
            if get is not None:
                cells[(shape, get)] += 1
                cell_hits[(shape, get)] += done
    total, hits = sum(shapes.values()), sum(shape_hits.values())
    table, other_n, other_k = {}, 0, 0
    for shape, n in shapes.most_common():
        if n < MIN_SHAPE_OFFERS:
            other_n, other_k = other_n + n, other_k + shape_hits[shape]
            continue
        k = shape_hits[shape]
        by_get = {}
        for (s, get), m in sorted(cells.items()):
            if s == shape:
                j = cell_hits[(s, get)]
                by_get[get] = {'offers': m, 'executed': j,
                               'p': round((j + PRIOR_STRENGTH * k / n) / (m + PRIOR_STRENGTH), 5)}
        table[shape] = {'offers': n, 'executed': k, 'p': round(k / n, 5), 'wilson95': wilson(k, n), 'by_get': by_get}
    table['other'] = {'offers': other_n, 'executed': other_k,
                      'p': round(other_k / other_n, 5) if other_n else round(hits / total, 5),
                      'wilson95': wilson(other_k, other_n), 'by_get': {}}
    top = {b: {'offers': n, 'executed': bot_hits[b], 'p': round(bot_hits[b] / n, 4)}
           for b, n in bots.most_common(12)}
    return {
        'games': games, 'game_ids_sha256': sel['game_ids_sha256'], 'excluded_games': len(sel['excluded']),
        'offers': total, 'executed': hits, 'pooled_p': round(hits / total, 5), 'table': table,
        'top_proposers': top,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args(argv)
    result = fit(args.archive)
    recipe = {
        'script': 'scripts/openhex_trade_acceptance.py',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'selection': 'scripts/openhex_replay_rows.select with experiments/openhex-rows-v1.json (4p, ladder config, '
                     'completed, replay present; train + test)',
        'offer': 'tradeProposed without counterTo; executed iff a tradeExecuted carries its tradeId',
        'shape': 'offering counts high to low ":" requesting counts; shapes with fewer than '
                 f'{MIN_SHAPE_OFFERS} offers pooled into "other"',
        'cell': f'(shape, requested resource) for one-card requests: Beta-binomial mean shrunk to the shape rate '
                f'with {PRIOR_STRENGTH} virtual offers',
        'lookup': 'planner reads table[shape].by_get[resource].p, else table[shape].p, else table.other.p',
    }
    out = {'name': 'openhex-trade-acceptance', 'recipe': recipe, **result}
    text = json.dumps(out, indent=1) + '\n'
    if args.out:
        if args.out.exists():
            print(f'refused: {args.out} exists', file=sys.stderr)
            return 3
        args.out.write_text(text)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
