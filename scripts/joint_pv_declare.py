"""Write loop v2's game declarations once the trained policies are exported (their digests are pinned).

Stage 1, ``jpv2-alone-gs``: each policy with no search against loop 1's policy.
Stage 2, ``jpv2-search-p-gs`` or ``jpv2-search-w-gs``: ONE of them, the policy ``choose`` names from stage 1's receipts, in
the release's search against the release itself. Both are declared and reviewed beforehand on separate seeds; the other
is never run.

If W is not trained in time, P goes alone with no choice to make: ``jpv2-alone-p-gs``, then ``jpv2-search-p-gs``.

    python scripts/joint_pv_declare.py write [P]      (P: only the two declarations of the P-only path)
    python scripts/joint_pv_declare.py choose RECEIPTS_DIR
    python scripts/joint_pv_declare.py write size     (``jpv3-size-gs``: W's recipe at width 256 against W, both alone)
    python scripts/joint_pv_declare.py write selfplay-data   (one round of self-play from W; ``joint_pv_selfplay``)
    python scripts/joint_pv_declare.py write selfplay        (``jpv4-selfplay-gs``: the policy after that round against W)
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
STEMS = {'loop1': 'checkpoints/joint-loop1', 'P': 'checkpoints/joint-v2p', 'W': 'checkpoints/joint-v2w',
         'W256': 'checkpoints/joint-v3w', 'R1': 'checkpoints/joint-v4r1'}
BLOCKS = {'jpv2-alone-gs': [28200000, 2048], 'jpv2-alone-p-gs': [28210000, 2048],
          'jpv2-search-p-gs': [28220000, 8192], 'jpv2-search-w-gs': [28260000, 8192],
          'jpv3-size-gs': [28300000, 8192], 'jpv4-selfplay-gs': [28340000, 8192]}
SELFPLAY = {'train': [28400000, 50000], 'held': [28460000, 2000]}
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


def alone(keys):
    """Stage 1 for ``keys`` (P and W, or P only), each against loop 1's policy."""
    names = {'P': 'gs-p', 'W': 'gs-w'}
    both = len(keys) == 2
    arms = {'gs-loop1': f'{SEAT}make_policy_seat:{STEMS["loop1"]}',
            **{names[k]: f'{SEAT}make_policy_seat:{STEMS[k]}' for k in keys}}
    gates = [gate(f'F-alone-{k.lower()}', names[k], 'gs-loop1', .03, f'{k} alone beats loop 1\'s policy: one-sided LCB > 0')
             for k in keys]
    then = ('The policy with more wins here goes into the search; a tie goes to P (scripts/joint_pv_declare.py choose). '
            if both else 'P goes into the search. ')
    return config('jpv2-alone-gs' if both else 'jpv2-alone-p-gs', arms, gates,
                  {k: pin(STEMS[k]) for k in ('loop1', *keys)},
                  analysis={'alpha': .05 / len(keys), 'variance_floor': .25}, **({'multiplicity': 2} if both else {}),
                  question='Is a policy trained on 50,000 recorded games (two passes) clearly better alone than loop 1\'s '
                           '11.0%?',
                  reported=[{'field': 'F-w-minus-p', 'candidate': 'gs-w', 'control': 'gs-p'}] if both else [],
                  next_stage=then + 'Stage 2 runs whatever these gates say.')


def search(key, both):
    low = key.lower()
    out = config(
        f'jpv2-search-{low}-gs', {f'gs-search-{low}': f'{SEAT}make_search_served_seat:{STEMS[key]}', 'gs-r22': R22},
        [gate('F-search', f'gs-search-{low}', 'gs-r22', .007,
              f'Release 22 with {key} in u158\'s two roles beats Release 22: one-sided LCB > 0')],
        {key: pin(STEMS[key]), 'value_c02v': pin('checkpoints/value-c02v')},
        question=f'Does {key}, as proposer and first-move prior beside untouched c02v, improve Release 22\'s search?',
        condition=f'Runs only if stage 1 names {key}; otherwise it never runs.' if both else
                  'Runs after jpv2-alone-p-gs whatever its result.',
        sizing='8,192 seeds: a true +0.7 pp passes about 81% of the time, so a FAIL makes a gain of that size unlikely '
               'but does not exclude it.')
    # P's seat failed the strict trace check on one of its 8 seeds (28,252,772) before any game: after 507 equal decisions
    # float64 offers wool and float32 brick for the same lumber, 1.1e-7 apart in P(win). Same seeds, the arena's own rule.
    out['tiles_qualification'].update(near_tie={'tolerance': 1e-6, 'max_games': 1}, rule=(
        'float64 and float32 self-play traces on 8 seeds; a differing seed is accepted only as a rounding tie between '
        'trade offers within 1e-6 P(win) in both precisions, at most one game (scripts/tiles_near_tie.py)'))
    out['strict_preflight'] = (
        'Before the opt-in, at b560f1be: the strict check of jpv2-search-p-gs FAILED, float32 and float64 traces of '
        'the P search seat differed on 1 of 8 seeds (28252772), first at decision 507. jpv2-search-w-gs had not '
        'finished its strict check when both opted in.')
    return out


def declarations(only_p=False):
    return [alone(['P']), search('P', False)] if only_p else [alone(['P', 'W']), search('P', True), search('W', True)]


def size():
    """Does a larger policy win more games? One change between the arms: 4 layers of width 256 instead of 2 of 128."""
    return config(
        'jpv3-size-gs', {'gs-w': f'{SEAT}make_policy_seat:{STEMS["W"]}', 'gs-w256': f'{SEAT}make_policy_seat:{STEMS["W256"]}'},
        [gate('F-size', 'gs-w256', 'gs-w', .007, 'W256 alone beats W alone: one-sided LCB > 0')],
        {k: pin(STEMS[k]) for k in ('W', 'W256')},
        declared='2026-12-22, after W256 was trained and before any game of it',
        question='Trained on the same games with the same outcome weights and passes, does a policy with 2.74M trained '
                 'weights on frozen c02v win more alone than W with 0.46M?',
        offline='The size test that picked W256 (posted on #652) gained 0.030 log loss on one short pass, 63% of it from '
                'robber moves that the small network also learns with full training.',
        sizing='8,192 seeds: a true +0.7 pp passes about 81% of the time.')


def selfplay_data():
    """The games of one self-play round. ``status`` turns ``ready`` only with Jerry's yes to new games."""
    return {'name': 'jpv4-selfplay-data', 'kind': 'policy-selfplay', 'status': 'needs approval for new games',
            'question': 'Does one round of outcome-weighted self-play make W stronger alone?',
            'learner': weights('W'), 'past': [weights(k) for k in ('W', 'P', 'loop1')], 'temperature': 1.0,
            'split': SELFPLAY,
            'tables': 'even seeds: four learners; odd seeds: two learners and two past policies, seats from the seed',
            'training': 'joint_pv_policy.py weigh, group, train --init W --declaration THIS --arch H2 --epochs 1 --lr-head 3e-4',
            'before_the_arena': 'joint_pv_policy.py gain on the held split: the 95% interval of the weighted gain must '
                                'lie above 0, or the round has failed and no arena game is played'}


def weights(key):
    return {k: v for k, v in pin(STEMS[key]).items() if k != 'meta_sha256'}


def selfplay():
    """Is the policy after one round of self-play clearly stronger alone than W, where it started?"""
    return config(
        'jpv4-selfplay-gs', {'gs-w': f'{SEAT}make_policy_seat:{STEMS["W"]}', 'gs-r1': f'{SEAT}make_policy_seat:{STEMS["R1"]}'},
        [gate('F-round', 'gs-r1', 'gs-w', .010, 'the round adds at least 0.7 pp alone, one-sided LCB > 0', min_point=.007)],
        {k: pin(STEMS[k]) for k in ('W', 'R1')},
        declared='2026-12-22, before any self-play game',
        question='Does one round of outcome-weighted self-play make W win more alone at GoodSettler tables, which it never '
                 'trained on?',
        limitations=['One training seed.', 'GoodSettler is the offline approximation (qualified accel build), evaluation only.',
                     f'Training data: {SELFPLAY["train"][1]:,} self-play games sampled from W; no GoodSettler moves.'],
        next_stage='PASS: ask for a second round. FAIL: policy self-play stops at this size and recipe.')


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
        single = {'size': size, 'selfplay-data': selfplay_data, 'selfplay': selfplay}.get(''.join(sys.argv[2:]))
        for c in [single()] if single else declarations(sys.argv[2:] == ['P']):
            path = ROOT / 'experiments' / f'{c["name"]}.json'
            path.write_text(json.dumps(c, indent=2) + '\n')
            print(path.name, c.get('seeds') or c['split'], c.get('power', {}).get('joint_pass_probability'))
    else:
        print(*choose(sys.argv[2]))
