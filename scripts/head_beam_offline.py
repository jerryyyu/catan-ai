"""Offline check of the head-beam seats (scripts/vpto_head_beam.py) on GS-table decisions. Descriptive; no screen.

Games: the arena's own ``tools.openhex.arena.play_game`` (LocalTable, pinned reference engine) with Release 20's fast
seat (``vpto_head_beam`` flags off = ``vpto_perf_v3`` on ``checkpoints/value-c01vm``, the float32 global kernel as
screened) in the candidate chair against three GoodSettler seats (``tools.openhex.goodsettler:make:uniform``), the
GS-table of the DEV screens. Release 20 plays every move; at each of its ranked plan picks (the decisions where u158 is
read: the lazy picker's ``_pick`` with the beam extension) each arm replans the same position from the same bound
public context with its own planner built from the same derived seed (``_pick`` only: no arm state advances, nothing
it does reaches the table). Stops after ``--decisions`` ranked picks.

Per decision and arm: the beam's plans (the plans ``union_paths`` adds to the production menu), the picked plan and
its first move, and the arm's ``_pick`` wall time. Readouts vs Release 20's served pick:

* ``beam_changed``: the arm's beam plans (as a set) differ from Release 20's;
* ``pick_changed`` / ``first_move_changed``: the arm picks another plan / another first move;
* ``beam_recall``: Release 20's served pick is in the arm's menu (production + beam plans), overall and on the
  decisions where it came from Release 20's beam (not the production menu);
* ``ms``: per-pick wall time (mean / p50 / p95) and the head's extra node rows per pick.

``calibrate`` (no head arm needs a scale): on the non-decisive picks Release 20 itself computes the u158 prior, the
prior-only raw arm (u158 beam, so the same scored plans) computes the head prior on the same plans; the scale is the
pooled within-pick SD of u158's first-move prior over the scored first moves divided by the head's.

    scripts/cython_run.py -- env CATAN_TILES_ACCEL=1 CATAN_ARENA_TILES_DTYPE=float32 \\
        python scripts/head_beam_offline.py calibrate --decisions 500 --seed 23700000 --out runs/head-beam-cal.json
    ... python scripts/head_beam_offline.py check --decisions 500 --seed 23700000 --out runs/head-beam-check.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

GS = 'plugin:tools.openhex.goodsettler:make:uniform'
SHADOW = 'plugin:scripts.head_beam_offline:make_shadow_seat:'
ARMS = {'calibrate': {'prior_raw': ('u158', 'head-raw')},
        'check': {'r20_twin': ('u158', 'u158'), 'full_cal': ('head', 'head-cal'), 'full_raw': ('head', 'head-raw'), 'noprior': ('head', 'none'),
                  'prior_cal': ('u158', 'head-cal'), 'prior_raw': ('u158', 'head-raw')}}
STATE = {'mode': None, 'rows': [], 'limit': 0}


def _k(x):
    return json.dumps(x, sort_keys=True)


def _first(seq):
    return seq[0] if seq else {'type': 'end_turn'}


def make_shadow_seat(*, client, color, seed, arg, counting=True):
    """Release 20's fast seat (flags off) that replans each ranked pick with every arm of ``STATE['mode']``."""
    from tools.openhex.decide_counted import R14_POLICY, policy_seat
    from vpto_head_beam import make_head_beam_planner

    def factory(derived_seed):
        served = make_head_beam_planner(arg, random.Random(derived_seed), beam='u158', prior='u158', record=True)
        arms = {name: make_head_beam_planner(arg, random.Random(derived_seed), beam=b, prior=p, record=True)
                for name, (b, p) in ARMS[STATE['mode']].items()}
        pick = type(served)._pick

        def shadow_pick(view, seat, fixed=True):
            served.hb_record.clear()
            t = time.perf_counter()
            out = pick(served, view, seat, fixed)
            ms = 1000 * (time.perf_counter() - t)
            rec = dict(served.hb_record)
            # not a ranked pick with the beam (u158 is not read there), or the sample is full
            if len(STATE['rows']) >= STATE['limit'] or 'menu' not in rec or 'pick' not in rec:
                return out
            row = {'game_seed': seed, 'turn': view.turn, 'seat': seat, 'r20': _summary(rec, ms, None), 'arms': {}}
            for name, bot in arms.items():
                bot.net.view, bot.net.rows = served.net.view, served.net.rows   # the same bound public context
                bot.hb_record.clear()
                before = dict(bot.hb_stats or {}).get('rows', 0)
                t = time.perf_counter()
                bot._pick(view, seat, fixed)
                arm_ms = 1000 * (time.perf_counter() - t)
                rows = (bot.hb_stats or {}).get('rows', 0) - before
                row['arms'][name] = _summary(dict(bot.hb_record), arm_ms, rows)
            STATE['rows'].append(row)
            return out

        served._pick = shadow_pick
        return served

    return policy_seat(R14_POLICY, client=client, color=color, seed=seed, counting=counting, factory=factory)


def _summary(rec, ms, rows):
    n_base, menu = rec['menu']
    prior = rec.get('prior')
    return {'menu': [_k(p) for p in menu], 'n_base': n_base, 'pick': _k(rec['pick']), 'first': _k(_first(rec['pick'])),
            'prior': prior, 'ms': round(ms, 3), 'head_rows': rows}


def _sd_over_scored(prior):
    if prior is None:
        return None
    idx = {m: i for i, m in enumerate(prior['moves'])}
    vals = [prior['scores'][idx[m]] for m in dict.fromkeys(prior['first_moves'])]
    return statistics.pstdev(vals) if len(vals) >= 2 else None


def calibration(rows):
    """Pooled within-pick SD ratio u158 / head (raw) over picks where both priors exist on >= 2 first moves."""
    vu, vh, n = 0.0, 0.0, 0
    for r in rows:
        a, b = r['r20']['prior'], r['arms']['prior_raw']['prior']
        if a is None or b is None or a['first_moves'] != b['first_moves']:
            continue
        su, sh = _sd_over_scored(a), _sd_over_scored(b)
        if su is None or sh is None:
            continue
        vu, vh, n = vu + su * su, vh + sh * sh, n + 1
    if not n or vh <= 0:
        raise ValueError('no comparable priors')
    return {'picks': n, 'u158_sd': math.sqrt(vu / n), 'head_raw_sd': math.sqrt(vh / n),
            'scale': math.sqrt(vu / vh)}


def readout(rows):
    def q(v, p):
        v = sorted(v)
        return v[min(len(v) - 1, int(p * len(v)))] if v else None

    out = {'decisions': len(rows), 'r20_ms': {'mean': statistics.fmean(r['r20']['ms'] for r in rows),
                                              'p50': q([r['r20']['ms'] for r in rows], .5),
                                              'p95': q([r['r20']['ms'] for r in rows], .95)}}
    beam_picks = [r for r in rows if r['r20']['pick'] in r['r20']['menu'][r['r20']['n_base']:]
                  and r['r20']['pick'] not in r['r20']['menu'][:r['r20']['n_base']]]
    out['r20_pick_from_beam_only'] = len(beam_picks)
    for name in rows[0]['arms']:
        a = [r['arms'][name] for r in rows]
        base = [r['r20'] for r in rows]
        bc = [set(x['menu'][x['n_base']:]) != set(y['menu'][y['n_base']:]) for x, y in zip(a, base)]
        rec_all = [y['pick'] in x['menu'] for x, y in zip(a, base)]
        rec_beam = [r['arms'][name]['menu'].count(r['r20']['pick']) > 0 for r in beam_picks]
        ms = [x['ms'] for x in a]
        hr = [x['head_rows'] for x in a if x['head_rows'] is not None]
        out[name] = {'beam_changed': sum(bc) / len(bc),
                     'pick_changed': sum(x['pick'] != y['pick'] for x, y in zip(a, base)) / len(a),
                     'first_move_changed': sum(x['first'] != y['first'] for x, y in zip(a, base)) / len(a),
                     'beam_recall_of_r20_pick': sum(rec_all) / len(rec_all),
                     'beam_recall_of_r20_beam_pick': (sum(rec_beam) / len(rec_beam)) if rec_beam else None,
                     'beam_plans_mean': statistics.fmean(len(x['menu']) - x['n_base'] for x in a),
                     'r20_beam_plans_mean': statistics.fmean(len(y['menu']) - y['n_base'] for y in base),
                     'ms': {'mean': statistics.fmean(ms), 'p50': q(ms, .5), 'p95': q(ms, .95)},
                     'head_rows_per_pick': {'mean': statistics.fmean(hr), 'p95': q(hr, .95)} if hr else None}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', choices=sorted(ARMS))
    p.add_argument('--decisions', type=int, default=500)
    p.add_argument('--seed', type=int, default=23700000)
    p.add_argument('--stem', default='checkpoints/value-c01vm')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists')
    from tools.openhex.arena import play_game, source_revision
    import vpto_head_beam as hb
    import importlib
    seat_module = importlib.import_module(SHADOW.split(':')[1])   # the arena imports the seat by this name
    STATE = seat_module.STATE   # noqa: N806 (the seat module's state, not __main__'s copy)
    STATE.update(mode=args.mode, rows=[], limit=args.decisions)
    revision = source_revision()
    started = time.perf_counter()
    games, seed = [], args.seed
    import torch
    torch.set_num_threads(1)
    while len(STATE['rows']) < args.decisions:
        rotation = seed % 4
        n0 = len(STATE['rows'])
        row, _think = play_game(seed, rotation, [SHADOW + args.stem, GS, GS, GS])
        games.append({'seed': seed, 'rotation': rotation, 'decisions': len(STATE['rows']) - n0,
                      'crash': row['crash'], 'healthy': row['healthy'], 'truncated': row['truncated'],
                      'fallbacks': row['fallbacks'], 'bridge_errors': row['bridge_errors']})
        if row['crash'] or not row['healthy']:
            raise RuntimeError(f'game {seed}: unhealthy ({row["crash"]})')
        print(f'game {seed}: {len(STATE["rows"])} decisions, {time.perf_counter() - started:.0f}s', flush=True)
        seed += 1
    rows = STATE['rows'][:args.decisions]
    receipt = {'mode': args.mode, 'arms': ARMS[args.mode], 'stem': args.stem, 'seed0': args.seed,
               'table': [SHADOW + args.stem, GS, GS, GS], 'revision': revision,
               'tiles_dtype': os.environ.get('CATAN_ARENA_TILES_DTYPE'), 'games': games,
               'scales': {'beam': hb.BEAM_SCALE, 'prior': hb.PRIOR_SCALE},
               'elapsed_s': round(time.perf_counter() - started, 1)}
    if args.mode == 'calibrate':
        receipt['calibration'] = calibration(rows)
    else:
        receipt['readout'] = readout(rows)
        try:
            receipt['calibration_check'] = calibration(rows)
        except ValueError:
            pass
    body = json.dumps({**receipt, 'rows_sha256': hashlib.sha256(_k(rows).encode()).hexdigest()}, indent=1)
    out.write_text(body)
    Path(f'{out}.rows.jsonl').write_text(''.join(_k(r) + '\n' for r in rows))
    print(json.dumps({k: receipt[k] for k in receipt if k in ('calibration', 'readout', 'elapsed_s')}, indent=1))


if __name__ == '__main__':
    main()
