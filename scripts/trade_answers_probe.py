"""Trigger-rate probe for the trade-answer arms (experiments/trade-answers-probe-r15-v1.json). Descriptive only.

Plays the Release 15 seat (``value_swap_seat.make_r15_seat``) unchanged against the configured opponents on the
OpenHex arena table and observes it: at every answerable offer to our seat (``trade_answers_r15.answer_options`` on
the counted view the seat decided on, never hidden state) it records the proposer, its public points and
development-card count, Release 15's answer, what each arm would answer (``arm_answer``; the value arm's four win
probabilities) and the value arm's added time. A wrapper on the table's submit snapshots every player's true points at
each turn start (a descriptive label only, never shown to any seat), so "accepted from a seat at >= 8 true points that
won in its next turn" can be counted.

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 python scripts/trade_answers_probe.py \\
        --config experiments/trade-answers-probe-r15-v1.json --out runs/trade-answers-probe-r15-v1 --workers 4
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

KIND = 'trade-answers-probe'


class Hook:
    def __init__(self, inner, probe):
        self.inner, self.probe = inner, probe

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def choose(self, view, seat):
        return self.probe.observe(self.inner, view, seat)


class Probe:
    def __init__(self, bridge, table):
        self.bridge, self.table = bridge, table
        self.hooked = False
        self.offers: list[dict] = []
        self.seats_seen: set = set()

    def __getattr__(self, name):
        return getattr(self.bridge, name)

    def decide(self, state, me, board, **kw):
        if not self.hooked:
            policy = self.bridge.policy_for(kw['game_id'])
            policy.inner = Hook(policy.inner, self)
            self.hooked = True
        return self.bridge.decide(state, me, board, **kw)

    def observe(self, inner, view, seat):
        from scripts import trade_answers_r15 as ta
        self.seats_seen.add(seat)
        t0 = time.perf_counter()
        action = inner.choose(view, seat)
        base_ms = 1000 * (time.perf_counter() - t0)
        options = ta.answer_options(view)
        if options is None:
            return action
        owner = view.trade_offer['owner']
        t0 = time.perf_counter()
        value = ta.value_answer(inner, view, seat)
        value_ms = 1000 * (time.perf_counter() - t0)
        accept = options[0]
        rule = ta.arm_answer('rule', inner, view, seat, action)
        self.offers.append({
            'turn': self.table.state.turn_number, 'owner': owner,
            'owner_points': view.players[owner].public_points, 'owner_dev': view.players[owner].development_count,
            'own_points': view.players[seat].public_points, 'offer': view.trade_offer,
            'served_accept': action == accept, 'rule_accept': rule == accept, 'value_accept': value['accept'],
            'ours': value['ours'], 'owner_p': value['owner'], 'leader': ta.leader(view, owner),
            'base_ms': round(base_ms, 3), 'value_ms': round(value_ms, 3)})
        return action


def play(task: dict) -> dict:
    from tools.openhex import arena
    from tools.openhex.client import LocalTable, SeatDriver
    seed, rotation, config = task['seed'], task['rotation'], task['config']
    t0 = time.perf_counter()
    table = LocalTable(seed, max_actions=config['max_actions'])
    colors = table.colors
    refused = dict.fromkeys(colors, 0)
    turns: list[dict] = []
    submit = table.submit

    def counted(color, action):
        result = submit(color, action)
        if not result['success']:
            refused[color] += 1
        state = table.state
        key = (state.turn_number, state.current_player.value)
        if not turns or (turns[-1]['turn'], turns[-1]['owner']) != key:
            turns.append({'turn': key[0], 'owner': key[1],
                          'vp': {c.value: state.compute_vp(c) for c in state.turn_order}})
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
    for o in probe.offers:   # true points of the proposer at the start of the offer's turn (descriptive label)
        o['owner_color'] = colors[o['owner']] if o['owner'] < len(colors) else None
        start = [t for t in turns if t['turn'] <= o['turn']]
        o['owner_true_points'] = start[-1]['vp'].get(o['owner_color']) if start else None
    row = {'seed': seed, 'rotation': rotation, 'colors': colors, 'color': me, 'winner': winner,
           'won': winner == me, 'final_turn': outcome['turns'], 'actions': outcome['actions'],
           'truncated': winner is None and crash is None, 'rejected': sum(refused.values()), 'errors': errors,
           'fallbacks': fallbacks, 'crash': crash, 'seat_check': sorted(probe.seats_seen) == [rotation],
           'offers': probe.offers,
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


def summarize(rows: list[dict]) -> dict:
    games = len(rows)
    offers = [o for r in rows for o in r.get('offers', [])]
    n = len(offers)
    served = sum(o['served_accept'] for o in offers)
    rule_flips = sum(o['served_accept'] != o['rule_accept'] for o in offers)
    value_flips = sum(o['served_accept'] != o['value_accept'] for o in offers)
    v_acc_to_rej = sum(o['served_accept'] and not o['value_accept'] for o in offers)
    v_rej_to_acc = sum(not o['served_accept'] and o['value_accept'] for o in offers)
    games_rule = sum(any(o['served_accept'] != o['rule_accept'] for o in r.get('offers', [])) for r in rows)
    games_value = sum(any(o['served_accept'] != o['value_accept'] for o in r.get('offers', [])) for r in rows)
    leader_true = [o for o in offers if (o.get('owner_true_points') or 0) >= 8]
    return {
        'games': games, 'healthy': sum(bool(r.get('healthy')) for r in rows),
        'crashes': sum(bool(r.get('crash')) for r in rows), 'truncated': sum(bool(r.get('truncated')) for r in rows),
        'fallbacks': sum(r.get('fallbacks', 0) for r in rows), 'rejected': sum(r.get('rejected', 0) for r in rows),
        'won': sum(bool(r.get('won')) for r in rows),
        'offers': n, 'offers_per_game': round(n / games, 2) if games else None,
        'release15_accepts': served, 'release15_accept_rate': round(served / n, 4) if n else None,
        'rule_trigger_offers': sum(o['leader'] for o in offers),
        'rule_flips': rule_flips, 'rule_flip_rate_of_offers': round(rule_flips / n, 4) if n else None,
        'rule_flip_rate_of_accepts': round(rule_flips / served, 4) if served else None,
        'rule_changed_games': games_rule, 'rule_changed_games_wilson': wilson(games_rule, games),
        'value_accepts': sum(o['value_accept'] for o in offers),
        'value_flips': value_flips, 'value_flip_rate_of_offers': round(value_flips / n, 4) if n else None,
        'value_accept_to_reject': v_acc_to_rej, 'value_reject_to_accept': v_rej_to_acc,
        'value_changed_games': games_value, 'value_changed_games_wilson': wilson(games_value, games),
        'accepted_from_true_8plus': sum(o['served_accept'] for o in leader_true),
        'offers_from_true_8plus': len(leader_true),
        'accepted_from_true_8plus_owner_won_within_a_round': sum(
            o['served_accept'] and r.get('winner') == o['owner_color'] and r.get('final_turn', 0) - o['turn'] <= 4
            for r in rows for o in r.get('offers', []) if (o.get('owner_true_points') or 0) >= 8),
        'rule_declines_of_true_8plus_accepts': sum(o['served_accept'] and not o['rule_accept'] for o in leader_true),
        'value_ms': _q([o['value_ms'] for o in offers]), 'base_ms': _q([o['base_ms'] for o in offers]),
        'value_ms_max': round(max((o['value_ms'] for o in offers), default=0), 3),
    }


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
