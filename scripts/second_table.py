"""Read the second-table measurement (experiments/second-table.json): releases against each other on the same boards.

Every receipt is checked as for a verdict (declared line-up, complete boards, sealed identities, totals). The unit is a board:
the mean over the table's line-ups and four seats, so whatever the line-ups on one board share is in the interval.
Intervals are two-sided 95%. A board with a catanrl ReplayError is void for every release at that table. Any other unhealthy
game stops the reading. This decides nothing: it prints differences and intervals.

    second_table.py experiments/second-table.json runs/second-table-v1 --out runs/second-table-v1/reading.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

Z95, Z90 = 1.959964, 1.644854
KNOWN_CRASH = 'ReplayError'


class Refused(ValueError):
    pass


def interval(diffs, floor):
    n, point = len(diffs), fmean(diffs)
    sd = stdev(diffs)
    se = sd / math.sqrt(n)
    return {'points': 100 * point, 'ci95': [100 * (point - Z95 * se), 100 * (point + Z95 * se)], 'se': 100 * se, 'boards': n,
            # the screens' own bar: one-sided 95%, spread of one line-up's board never taken below ``floor``
            'one_sided_95': 100 * (point - Z90 * max(se, floor / math.sqrt(n)))}


def boards(receipt, config, name, smoke=False):
    """({board: wins of 4}, void boards) of one checked receipt."""
    from scripts import openhex_arena as oa
    from tools.openhex import arena
    if receipt.get('config') != config:
        raise Refused(f'{name}: receipt of another declaration')
    if list(receipt.get('shard', [0, 1])) != [0, 1] and not smoke:
        raise Refused(f'{name}: only a part of the boards {receipt["shard"]}')
    arena.check_declared(receipt, name=name, config=config, label=name)
    oa.check_goodsettler_rows(receipt)
    oa.check_totals(receipt, name)
    sealed = receipt['admission']['policies']
    wins, void = {}, set()
    for row in arena.verify_inventory(receipt, name):
        crash = row.get('crash') or ''
        for position, spec in enumerate(row['seats']):
            if spec.startswith(oa.SCRATCH_SEAT) and not crash:
                seen = ((row.get('plugin_diagnostics') or {}).get(str(position)) or {}).get('runtime')
                if seen != sealed[spec]['scratch']:
                    raise Refused(f'{name} board {row["seed"]}: the from-scratch seat is not the sealed one')
        known = KNOWN_CRASH in crash and any('catanrl' in s for s in row['seats'])
        # the known crash excuses itself only: any other fault in the same game still stops the reading
        rest = {**row, 'crash': None, 'healthy': None} if known else row
        if known and arena.row_healthy(rest) and not row.get('truncated'):
            void.add(row['seed'])
        elif not arena.row_healthy(row) or row.get('truncated'):
            raise Refused(f'{name} board {row["seed"]} seat {row["rotation"]}: unhealthy or cut short ({crash or "no crash"}); explain it first')
        wins[row['seed']] = wins.get(row['seed'], 0) + bool(row['candidate_won'])
    return wins, void


def read(config, load, smoke=False):
    """The reading; ``load(name)`` returns a receipt (one at a time: each is large)."""
    releases, floor = config['releases'], config['analysis']['variance_floor']
    share, void, admission, source = {}, {t: set() for t in config['tables']}, None, None
    for table, lineups in config['tables'].items():
        for lineup, release in itertools.product(lineups, releases):
            name = f'{lineup}--{release}'
            receipt = load(name)
            if admission is None:
                admission, source = receipt['admission'], receipt['source']
            if receipt['admission'] != admission or receipt['source'] != source or source.get('dirty', True):
                raise Refused(f'{name}: another admission or source, or uncommitted code')
            share[lineup, release], bad = boards(receipt, config, name, smoke)
            void[table] |= bad
            del receipt
    out = {**({'smoke': True} if smoke else {}), 'source': source, 'tables': {}, 'void_boards': {t: sorted(v) for t, v in void.items()}}
    per = {}
    for table, lineups in config['tables'].items():
        keep = sorted(set(share[lineups[0], releases[0]]) - void[table])
        per[table] = {r: {b: fmean(share[x, r][b] for x in lineups) / 4 for b in keep} for r in releases}
        one = {(x, r): {b: share[x, r][b] / 4 for b in keep} for x in lineups for r in releases}

        def diff(a, b, of, keep=keep):
            return [of[b][k] - of[a][k] for k in keep]
        pairs = list(itertools.combinations(releases, 2))
        spread = {f'{a}->{b}': stdev(diff(a, b, per[table])) * math.sqrt(len(lineups)) for a, b in pairs}
        out['tables'][table] = {
            'boards': len(keep), 'games_per_release': 4 * len(lineups) * len(keep),
            'win_share': {r: 100 * fmean(per[table][r].values()) for r in releases},
            'differences': {f'{a}->{b}': interval(diff(a, b, per[table]), floor / math.sqrt(len(lineups))) for a, b in pairs},
            'by_lineup': {x: {'win_share': {r: 100 * fmean(one[x, r].values()) for r in releases},
                              'steps': {f'{a}->{b}': interval([one[x, b][k] - one[x, a][k] for k in keep], floor)
                                        for a, b in itertools.pairwise(releases)}} for x in lineups},
            'spread_per_lineup_board': spread}
    if set(per) == {'mixed', 'gs3'}:
        both = sorted(set(per['mixed'][releases[0]]) & set(per['gs3'][releases[0]]))
        steps = {}
        for a, b in itertools.pairwise(releases):
            gap = interval([(per['mixed'][b][k] - per['mixed'][a][k]) - (per['gs3'][b][k] - per['gs3'][a][k]) for k in both], 0.0)
            gap.pop('one_sided_95')
            gap['disagree'] = not gap['ci95'][0] <= 0 <= gap['ci95'][1]
            steps[f'{a}->{b}'] = gap
        out['mixed_gain_minus_gs_gain'] = steps
        out['tables_disagree'] = any(s['disagree'] for s in steps.values())
        out['order'] = {t: sorted(releases, key=lambda r: -out['tables'][t]['win_share'][r]) for t in per}
        out['would_pass_screen_bar_at_mixed'] = {
            f'{a}->{b}': out['tables']['mixed']['differences'][f'{a}->{b}']['one_sided_95'] > 0 for a, b in itertools.pairwise(releases)}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('receipts', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--smoke', action='store_true', help='accept a part of the boards; the output says so')
    args = parser.parse_args(argv)
    from tools.openhex.arena import PairingRefused, load_config
    config, sha = load_config(args.config)
    try:
        out = {'declaration_sha256': sha, **read(config, lambda n: json.loads((args.receipts / f'{n}.json').read_text()), args.smoke)}
    except (Refused, PairingRefused) as exc:
        print(f'refused: {exc}', file=sys.stderr)
        return 2
    text = json.dumps(out, indent=1)
    if args.out:
        with args.out.open('x') as handle:
            handle.write(text + '\n')
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
