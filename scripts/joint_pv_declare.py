"""Write loop v2's three game declarations once the trained policies are exported (their digests are pinned).

Stage 1, ``jpv2-alone-gs``: each policy with no search against loop 1's policy.
Stage 2, ``jpv2-search-p-gs`` or ``jpv2-search-w-gs``: ONE of them, the policy ``choose`` names from stage 1's receipts, in
the release's search against the release itself. Both are declared and reviewed beforehand on separate seeds; the other
is never run.

    python scripts/joint_pv_declare.py write
    python scripts/joint_pv_declare.py choose RECEIPTS_DIR
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GS = 'plugin:tools.openhex.goodsettler_accel:make:uniform'
SEAT = 'plugin:scripts.joint_pv_seats:'
R22 = 'plugin:scripts.r20_closer_dc:make_r20_closer_dc_seat:checkpoints/value-c02v'
STEMS = {'loop1': 'checkpoints/joint-loop1', 'P': 'checkpoints/joint-v2p', 'W': 'checkpoints/joint-v2w'}
BLOCKS = {'jpv2-alone-gs': [28200000, 2048], 'jpv2-search-p-gs': [28220000, 6144], 'jpv2-search-w-gs': [28250000, 6144]}
COMMON = {
    'kind': 'openhex-arena', 'role': 'dev', 'status': 'ready', 'max_actions': 5000,
    'declared': '2026-12-22, after the policies were trained and before any game of either',
    'analysis': {'alpha': .05, 'variance_floor': .25}, 'power': {'power': .8}, 'tiles_dtype': 'float32',
    'tiles_accel': True,
    'limitations': ['One training seed for each policy.',
                    'GoodSettler is the offline approximation (qualified accel build), evaluation only.',
                    'Training data: Release 20 seats of value-data-r20-500k-ultra train-0000..0049 (50,000 games requested, two passes), no '
                    'exploration.']}


def pin(stem):
    raw = (ROOT / f'{stem}.meta.json').read_bytes()
    return {'stem': stem, 'npz_sha256': json.loads(raw)['npz_sha256'], 'meta_sha256': hashlib.sha256(raw).hexdigest()}


def gate(field, candidate, control, alternative, meaning, min_point=None):
    return {'field': field, 'candidate': candidate, 'control': control, 'min_point': min_point, 'min_lcb': 0.0,
            'max_p95_ms': 2000, 'max_rejected': 0, 'alternative': alternative, 'planning_sigma': .25, 'meaning': meaning}


def config(name, arms, gates, artifacts, **text):
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
    from tools.openhex.arena import check_power
    base = json.loads((ROOT / 'experiments/joint-pv-loop1-gs.json').read_text())
    first, count = BLOCKS[name]
    out = {**COMMON, 'name': name, **text, 'seeds': [first, count], 'ladder_config': base['ladder_config'],
           'matchups': [{'name': n, 'candidate': s, 'opponents': [GS] * 3} for n, s in arms.items()], 'gates': gates,
           'tiles_qualification': {'seed': first + 4 * count, 'games': 8, 'rule': base['tiles_qualification']['rule']},
           'goodsettler_accel_runtime': base['goodsettler_accel_runtime'],
           'artifacts': {**artifacts, 'r13': base['artifacts']['r13']}}
    record = check_power(out)
    out['power'] = {'power': .8, 'joint_pass_probability': record['joint'], 'gates': record['gates']}
    return out


def declarations():
    alone = config(
        'jpv2-alone-gs', {'gs-loop1': f'{SEAT}make_policy_seat:{STEMS["loop1"]}',
                          'gs-p': f'{SEAT}make_policy_seat:{STEMS["P"]}', 'gs-w': f'{SEAT}make_policy_seat:{STEMS["W"]}'},
        [gate('F-alone-p', 'gs-p', 'gs-loop1', .03, 'P alone beats loop 1\'s policy: one-sided LCB > 0'),
         gate('F-alone-w', 'gs-w', 'gs-loop1', .03, 'W alone beats loop 1\'s policy: one-sided LCB > 0')],
        {k: pin(v) for k, v in STEMS.items()}, multiplicity=2, analysis={'alpha': .025, 'variance_floor': .25},
        question='Is a policy trained on 50,000 recorded games (two passes) clearly better alone than loop 1\'s 11.0%?',
        reported=[{'field': 'F-w-minus-p', 'candidate': 'gs-w', 'control': 'gs-p'}],
        next_stage='The policy with more wins here goes into the search; a tie goes to P (scripts/joint_pv_declare.py '
                   'choose). Stage 2 runs whatever these gates say.')
    out = [alone]
    for key in ('P', 'W'):
        low = key.lower()
        out.append(config(
            f'jpv2-search-{low}-gs', {f'gs-search-{low}': f'{SEAT}make_search_served_seat:{STEMS[key]}', 'gs-r22': R22},
            [gate('F-search', f'gs-search-{low}', 'gs-r22', .01,
                  f'Release 22 with {key} in u158\'s two roles beats Release 22: one-sided LCB > 0')],
            {key: pin(STEMS[key]), 'value_c02v': pin('checkpoints/value-c02v')},
            question=f'Does {key}, as proposer and first-move prior beside untouched c02v, improve Release 22\'s search?',
            condition=f'Runs only if stage 1 names {key}; otherwise it never runs.',
            sizing='6,144 seeds detect about +0.8 pp with 80% power. A true +0.7 pp passes about 71% of the time, so a '
                   'FAIL does not rule it out; a PASS or a near miss needs an 8,192-seed confirmation on fresh seeds.'))
    return out


def choose(folder, declaration=ROOT / 'experiments/jpv2-alone-gs.json'):
    """('P' or 'W', wins) from stage 1's three receipts, through the arena's own checks: the committed declaration, its
    seats and seed block, one sealed admission, GoodSettler's runtime in every game, summary totals, and no unhealthy
    game in any arm. The stage's gates may pass or fail; more wins goes on, a tie goes to P."""
    sys.path[:0] = [str(ROOT), str(ROOT / 'src')]
    from scripts.openhex_arena import check_goodsettler_rows, check_totals
    from tools.openhex import arena
    config = json.loads(Path(declaration).read_text())
    receipts = {}
    for m in config['matchups']:
        r = json.loads((Path(folder) / f'{m["name"]}.json').read_text())
        check_goodsettler_rows(r)
        receipts[m['name']] = check_totals(r, m['name'])
        if not all(map(arena.row_healthy, r['per_game'])) or r['truncated']:
            raise arena.PairingRefused(f'{m["name"]}: an unhealthy or truncated game')
    arena.verdict(config, receipts)   # raises on any other declaration, seat, seed block or admission
    wins = {key: receipts[name]['candidate']['wins'] for key, name in (('P', 'gs-p'), ('W', 'gs-w'))}
    return ('W' if wins['W'] > wins['P'] else 'P'), wins


if __name__ == '__main__':
    if sys.argv[1] == 'write':
        for c in declarations():
            path = ROOT / 'experiments' / f'{c["name"]}.json'
            path.write_text(json.dumps(c, indent=2) + '\n')
            print(path.name, c['seeds'], c['power']['joint_pass_probability'])
    else:
        print(*choose(sys.argv[2]))
