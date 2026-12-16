"""Trigger and flip-rate probe for the Release 16 value-heuristic arms (experiments/value-heuristics-probe-r16-v1.json).

Descriptive only. Plays the Release 16 seat (``value_swap_seat.make_r15_ta_value_seat``) unchanged against the
configured opponents on the OpenHex arena table and observes it on the counted view the seat decided on (never hidden
state). At each decision an arm of ``scripts/value_heuristics_r16.py`` owns it records Release 16's action, what the arm
would do, and the arm's time:

* ``to``: every ``ranked_offers`` call (the end-of-turn offer step): Release 16's next offer (first ranked offer not
  yet made this turn, else end the turn) vs the arm's (``to_ranked``), and both rankings' times;
* ``rb``: every move_robber / steal decision: kept when Release 16 follows a D2 knight plan, else ``rb_choice``;
* ``dc``: every discard step: ``dc_target`` and its step (``dc_action``) vs Release 16's card; per discard event the
  kept hand Release 16 reached vs the arm's target at the event's first step.

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 python scripts/value_heuristics_probe.py \\
        --config experiments/value-heuristics-probe-r16-v1.json --out runs/value-heuristics-probe-r16-v1 --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

KIND = 'value-heuristics-probe'


class Hook:
    def __init__(self, inner, probe):
        self.inner, self.probe = inner, probe

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def choose(self, view, seat):
        return self.probe.observe(self.inner, view, seat)


def _offer_key(offer):
    return json.dumps([offer['give'], offer['receive']], sort_keys=True)


def _next_offer(ranked, made):
    return next((o for _, o in ranked if _offer_key(o) not in made), None)


class Probe:
    def __init__(self, bridge, table):
        self.bridge, self.table = bridge, table
        self.hooked = False
        self.records: dict = {'to': [], 'rb': [], 'dc': []}
        self.seats_seen: set = set()

    def __getattr__(self, name):
        return getattr(self.bridge, name)

    def decide(self, state, me, board, **kw):
        if not self.hooked:
            policy = self.bridge.policy_for(kw['game_id'])
            planner = policy.inner
            policy.inner = Hook(planner, self)
            original = planner.ranked_offers
            planner.ranked_offers = lambda view, seat: self.offers(planner, original, view, seat)
            self.hooked = True
        return self.bridge.decide(state, me, board, **kw)

    def offers(self, planner, original, view, seat):
        from scripts import value_heuristics_r16 as vh
        made = list(planner._oh_made) if planner._oh_turn == view.turn else []
        t0 = time.perf_counter()
        served = original(view, seat)
        served_ms = 1000 * (time.perf_counter() - t0)
        t0 = time.perf_counter()
        arm = vh.to_ranked(planner, view, seat)
        arm_ms = 1000 * (time.perf_counter() - t0)
        a, b = _next_offer(served, made), _next_offer(arm, made)
        self.records['to'].append({'turn': view.turn, 'made': len(made), 'served': a, 'arm': b, 'flip': a != b,
                                   'served_n': len(served), 'arm_n': len(arm), 'served_ms': round(served_ms, 3),
                                   'arm_ms': round(arm_ms, 3)})
        return served

    def observe(self, inner, view, seat):
        from scripts import value_heuristics_r16 as vh
        self.seats_seen.add(seat)
        followed = inner.dev_stats['d2_followed']
        t0 = time.perf_counter()
        action = inner.choose(view, seat)
        base_ms = 1000 * (time.perf_counter() - t0)
        kinds = {a['type'] for a in view.actions}
        if kinds & {'move_robber', 'steal'}:
            row = {'turn': view.turn, 'step': 'steal' if 'steal' in kinds else 'move', 'served': action,
                   'base_ms': round(base_ms, 3)}
            if inner.dev_stats['d2_followed'] != followed:
                row.update(kept=True, flip=False)
            else:
                t0 = time.perf_counter()
                arm = vh.rb_choice(inner, view, seat)
                row.update(kept=False, arm=arm, flip=arm != action, arm_ms=round(1000 * (time.perf_counter() - t0), 3))
            self.records['rb'].append(row)
        elif 'discard' in kinds and view.discard_remaining.get(seat, 0) > 0:
            from catan_ai.engine import RESOURCES
            t0 = time.perf_counter()
            target, n = vh.dc_target(inner, view, seat)
            arm_ms = 1000 * (time.perf_counter() - t0)
            arm = vh.dc_action(view, seat, target)
            self.records['dc'].append({'turn': view.turn, 'k': view.discard_remaining[seat],
                                       'hand': [view.players[seat].resources[r] for r in RESOURCES],
                                       'target': list(target), 'sets': n, 'served': action, 'arm': arm,
                                       'flip': arm != action, 'arm_ms': round(arm_ms, 3), 'base_ms': round(base_ms, 3)})
        return action


def play(task: dict) -> dict:
    from tools.openhex import arena
    from tools.openhex.client import LocalTable, SeatDriver
    seed, rotation, config = task['seed'], task['rotation'], task['config']
    t0 = time.perf_counter()
    table = LocalTable(seed, max_actions=config['max_actions'])
    colors = table.colors
    refused = dict.fromkeys(colors, 0)
    submit = table.submit

    def counted(color, action):
        result = submit(color, action)
        if not result['success']:
            refused[color] += 1
        return result
    table.submit = counted
    specs = [config['candidate'], *config['opponents']]
    by_position = arena.seat_assignment(specs, rotation)
    seats, probe = {}, None
    for position, color in enumerate(colors):
        slot = (position - rotation) % 4
        s = arena.make_seat(by_position[position], table, color, arena.participant_seed(seed, rotation, slot),
                            f'arena-{seed}-r{rotation}-{color}')
        if position == rotation:
            s.bridge = probe = Probe(s.bridge, table)
        table.seats[color] = seats[color] = s
    crash = None
    try:
        outcome = table.play()
    except Exception as exc:  # noqa: BLE001 (a crash is an unhealthy game, recorded)
        crash = f'{type(exc).__name__}: {exc}'[:500]
        outcome = {'winner': None, 'actions': table.actions, 'turns': table.state.turn_number,
                   'vp': {c.value: table.state.compute_vp(c) for c in table.state.turn_order}}
    errors = fallbacks = 0
    for color in colors:
        s = seats[color]
        if isinstance(s, SeatDriver):
            errors += s.stats.get('errors', 0)
            fallbacks += getattr(s.bridge, 'reply_fallbacks', 0)
            s.bridge.end_game(s.game_id)
        else:
            errors += int((getattr(s, 'stats', None) or {}).get('errors', 0))
            close = getattr(s, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001
                    crash = crash or f'{type(exc).__name__}: {exc}'[:500]
    me, winner = colors[rotation], outcome['winner']
    row = {'seed': seed, 'rotation': rotation, 'colors': colors, 'color': me, 'winner': winner,
           'won': winner == me, 'final_turn': outcome['turns'], 'actions': outcome['actions'],
           'truncated': winner is None and crash is None, 'rejected': sum(refused.values()), 'errors': errors,
           'fallbacks': fallbacks, 'crash': crash, 'seat_check': sorted(probe.seats_seen) == [rotation],
           'records': probe.records,
           'action_trace_sha256': hashlib.sha256(json.dumps(table.log, sort_keys=True).encode()).hexdigest()}
    row['healthy'] = not (row['rejected'] or errors or crash) and row['seat_check']
    row['seconds'] = round(time.perf_counter() - t0, 2)
    return row


def _task(task):
    try:
        return play(task)
    except Exception as exc:  # noqa: BLE001
        return {'seed': task['seed'], 'rotation': task['rotation'], 'crash': f'{type(exc).__name__}: {exc}'[:500],
                'healthy': False}


def _q(values, qs=(.5, .9, .95, .99)):
    v = sorted(values)
    return {f'p{round(q * 100)}': round(v[min(len(v) - 1, int(math.ceil(q * len(v))) - 1)], 3) for q in qs} if v else {}


def wilson(k, n, z=1.96):
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def discard_events(records):
    """Per discard event (consecutive steps of one turn): the arm's target at the first step vs the hand Release 16
    kept."""
    events, cur = [], None
    for r in records:
        if cur is None or r['turn'] != cur['turn'] or r['k'] >= cur['last_k']:
            cur = {'turn': r['turn'], 'first': r, 'kept': list(r['hand']), 'last_k': r['k']}
            events.append(cur)
        names = ['brick', 'lumber', 'wool', 'grain', 'ore']
        cur['kept'][names.index(r['served']['resource'])] -= 1
        cur['last_k'] = r['k']
    return [{'turn': e['turn'], 'cards': e['first']['k'], 'sets': e['first']['sets'], 'target': e['first']['target'],
             'kept': e['kept'], 'flip': e['kept'] != e['first']['target']} for e in events]


def summarize(rows: list[dict]) -> dict:
    games = len(rows)
    out = {'games': games, 'healthy': sum(bool(r.get('healthy')) for r in rows),
           'crashes': sum(bool(r.get('crash')) for r in rows), 'truncated': sum(bool(r.get('truncated')) for r in rows),
           'fallbacks': sum(r.get('fallbacks', 0) for r in rows), 'rejected': sum(r.get('rejected', 0) for r in rows),
           'won': sum(bool(r.get('won')) for r in rows)}
    rec = [r.get('records') or {'to': [], 'rb': [], 'dc': []} for r in rows]
    to = [x for g in rec for x in g['to']]
    changed = sum(any(x['flip'] for x in g['to']) for g in rec)
    out['to'] = {'calls': len(to), 'calls_per_game': round(len(to) / games, 2) if games else None,
                 'served_offers': sum(x['served'] is not None for x in to), 'arm_offers': sum(x['arm'] is not None for x in to),
                 'flips': sum(x['flip'] for x in to), 'flip_rate': round(sum(x['flip'] for x in to) / len(to), 4) if to else None,
                 'served_offer_arm_none': sum(x['served'] is not None and x['arm'] is None for x in to),
                 'served_none_arm_offer': sum(x['served'] is None and x['arm'] is not None for x in to),
                 'changed_games': changed, 'changed_games_wilson': wilson(changed, games),
                 'arm_ms': _q([x['arm_ms'] for x in to]), 'served_ms': _q([x['served_ms'] for x in to]),
                 'extra_ms': _q([x['arm_ms'] - x['served_ms'] for x in to]),
                 'arm_ms_max': round(max((x['arm_ms'] for x in to), default=0), 3)}
    rb = [x for g in rec for x in g['rb']]
    owned = [x for x in rb if not x['kept']]
    changed = sum(any(x['flip'] for x in g['rb']) for g in rec)
    out['rb'] = {'decisions': len(rb), 'd2_kept': len(rb) - len(owned), 'owned': len(owned),
                 'owned_per_game': round(len(owned) / games, 2) if games else None,
                 'moves': sum(x['step'] == 'move' for x in owned), 'steals': sum(x['step'] == 'steal' for x in owned),
                 'flips': sum(x['flip'] for x in owned),
                 'flip_rate': round(sum(x['flip'] for x in owned) / len(owned), 4) if owned else None,
                 'move_flips': sum(x['flip'] for x in owned if x['step'] == 'move'),
                 'changed_games': changed, 'changed_games_wilson': wilson(changed, games),
                 'arm_ms': _q([x['arm_ms'] for x in owned]),
                 'arm_ms_max': round(max((x['arm_ms'] for x in owned), default=0), 3)}
    dc = [x for g in rec for x in g['dc']]
    events = [e for g in rec for e in discard_events(g['dc'])]
    changed = sum(any(e['flip'] for e in discard_events(g['dc'])) for g in rec)
    out['dc'] = {'steps': len(dc), 'events': len(events), 'events_per_game': round(len(events) / games, 2) if games else None,
                 'step_flips': sum(x['flip'] for x in dc), 'event_flips': sum(e['flip'] for e in events),
                 'event_flip_rate': round(sum(e['flip'] for e in events) / len(events), 4) if events else None,
                 'max_sets': max((x['sets'] for x in dc), default=0),
                 'capped_events': sum(e['sets'] >= 500 for e in events),
                 'changed_games': changed, 'changed_games_wilson': wilson(changed, games),
                 'arm_ms': _q([x['arm_ms'] for x in dc]),
                 'arm_ms_max': round(max((x['arm_ms'] for x in dc), default=0), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--analyze', action='store_true')
    args = ap.parse_args()
    if args.analyze:
        rows = [json.loads(line) for line in (args.out / 'games.jsonl').read_text().splitlines()]
        print(json.dumps(summarize(rows), indent=1))
        return 0
    config = json.loads(args.config.read_text())
    if config.get('kind') != KIND:
        raise SystemExit(f'config kind must be {KIND!r}')
    if args.out.exists():
        print(f'{args.out} exists; a new run needs a new folder', file=sys.stderr)
        return 3
    from catan_ai.engine import BACKEND
    from catan_ai.experiments import source_files
    from tools.openhex.arena import source_revision
    from scripts._worker_env import single_thread_blas
    first, boards = config['seeds']
    tasks = [{'seed': s, 'rotation': r, 'config': config} for s in range(first, first + boards) for r in range(4)]
    args.out.mkdir(parents=True)
    rev = source_revision()
    start = time.monotonic()
    os.environ['PYTHONHASHSEED'] = '0'
    rows = []
    with single_thread_blas(args.workers), (args.out / 'games.jsonl').open('w') as fh:
        with concurrent.futures.ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = [pool.submit(_task, t) for t in tasks]
            for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                row = fut.result()
                rows.append(row)
                fh.write(json.dumps(row) + '\n')
                fh.flush()
                if done % 8 == 0 or done == len(tasks):
                    print(f'[{done}/{len(tasks)}] {time.monotonic() - start:.0f}s crash={row.get("crash")}', flush=True)
    if source_revision() != rev:
        raise SystemExit('source changed during the run')
    rows.sort(key=lambda r: (r['seed'], r['rotation']))
    summary = summarize(rows)
    receipt = {'config': config, 'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
               'source': rev, 'backend': BACKEND,
               'source_files_sha256': hashlib.sha256(json.dumps(source_files(), sort_keys=True).encode()).hexdigest(),
               'workers': args.workers, 'elapsed_s': round(time.monotonic() - start, 1), 'summary': summary,
               'per_game': [{k: r.get(k) for k in ('seed', 'rotation', 'color', 'winner', 'won', 'final_turn',
                                                     'truncated', 'healthy', 'crash', 'rejected', 'seconds',
                                                     'action_trace_sha256')} for r in rows]}
    (args.out / 'receipt.json').write_text(json.dumps(receipt, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
