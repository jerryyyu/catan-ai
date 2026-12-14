"""Missed-win audit of Release 15 vs 3x catanrl on the OpenHex arena (experiments/finish-audit-r15-v1.json).

Descriptive; plays the Release 15 seat (``value_swap_seat.make_r15_seat``) unchanged and only observes it. Every game
is one board in one rotation; the candidate seat's per-game planner gets a hook (as ``habit_forks.Hook``) that, at
each of our decisions with own points (victory-point cards included) >= ``EXACT_POINTS`` in the roll / actions /
free_roads phases, records on the view the seat decided on (the card-counted view, never hidden state):

(a) ``finish_r15.exact_win`` with the audit cap (``AUDIT_NODES``; ``capped`` says when it was not exhaustive) and
    with the variant's cap (``EXACT_NODES``);
(b) Release 15's action; a found win is "taken" when we win in that same OpenHex turn;
(c) in the actions phase, ``finish_r15.next_turn`` on the seat's card-counted world: the next-turn win chance of
    Release 15's action and of the best candidate first action (``finish_search`` estimate, 128 dice samples);
and whether the finish variant (``planner_hybrid_158k_d12_fin``) would choose a different action here (its change
rate sizes the screen), with the variant's added latency. At our robber decisions it records the leader by public
points and that leader's best tile (production pips); at our trade responses, the offerer and our answer. A wrapper
on the table's submit snapshots every player's true points at each turn start (a descriptive label for "an opponent
at >= 8"; never shown to any seat).

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- uv run --group native \\
        --with numpy --with torch==2.15.0 python scripts/finish_audit.py \\
        --config experiments/finish-audit-r15-v1.json --out runs/finish-audit-r15-v1 --workers 6
    python scripts/finish_audit.py --analyze runs/finish-audit-r15-v1   # re-summarize a finished run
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

KIND = 'finish-audit'


def _pips(n):
    return 0 if n is None else 6 - abs(7 - n)


def best_tile(view, seat) -> int | None:
    """The tile where ``seat``'s buildings collect the most pips (the robber's defensive target)."""
    player = view.players[seat]
    score = {}
    for i, tile in enumerate(view.board.tiles):
        w = sum(2 if v in player.cities else 1 if v in player.settlements else 0 for v in tile.vertices)
        if w and tile.number is not None:
            score[i] = w * _pips(tile.number)
    return max(score, key=lambda i: (score[i], -i)) if score else None


class Hook:
    def __init__(self, inner, probe):
        self.inner, self.probe = inner, probe

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def choose(self, view, seat):
        return self.probe.observe(self.inner, view, seat)


class Probe:
    """Wraps our seat's bridge and records the audit fields at our decisions."""

    def __init__(self, bridge, table, config):
        self.bridge, self.table, self.config = bridge, table, config
        self.hooked = False
        self.records: list[dict] = []
        self.robber: list[dict] = []
        self.trades: list[dict] = []
        self.knight_turns: set = set()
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
        from scripts import finish_r15 as fr
        turn = self.table.state.turn_number
        self.seats_seen.add(seat)
        if view.phase in ('roll', 'actions') and any(
                a['type'] == 'play_development' and a['card'] == 'knight' for a in view.actions):
            self.knight_turns.add(turn)
        points = fr.own_points(view, seat)
        probe = points >= fr.EXACT_POINTS and view.phase in fr.EXACT_PHASES
        rec = None
        if probe:
            t0 = time.perf_counter()
            plan, info = fr.exact_win(view, seat, node_cap=self.config['audit_nodes'])
            t1 = time.perf_counter()
            vplan, vinfo = fr.exact_win(view, seat, node_cap=fr.EXACT_NODES)
            t2 = time.perf_counter()
            rec = {'turn': turn, 'engine_turn': view.turn, 'phase': view.phase, 'points': points,
                   'public_points': view.players[seat].public_points,
                   'exact': plan, 'exact_nodes': info['nodes'], 'exact_capped': info['capped'],
                   'exact_ms': round(1000 * (t1 - t0), 2), 'variant_exact': bool(vplan),
                   'variant_capped': vinfo['capped'], 'variant_exact_ms': round(1000 * (t2 - t1), 2),
                   '_variant_first': vplan[0] if vplan else None}
        t0 = time.perf_counter()
        action = inner.choose(view, seat)
        base_ms = 1000 * (time.perf_counter() - t0)
        if view.phase == 'robber' and action.get('type') == 'move_robber':
            opponents = [s for s in range(len(view.players)) if s != seat]
            leader = max(opponents, key=lambda s: (view.players[s].public_points, -s))
            self.robber.append({'turn': turn, 'tile': action['tile'], 'leader': leader,
                                'leader_points': view.players[leader].public_points,
                                'best': {s: best_tile(view, s) for s in opponents}})
        if view.phase == 'trade_response' and view.trade_offer is not None:
            self.trades.append({'turn': turn, 'owner': view.trade_offer.get('owner'), 'action': action['type']})
        if rec is None:
            return action
        rec.update(action=action, base_ms=round(base_ms, 2))
        next_ms = 0.0
        variant = rec.pop('_variant_first')
        if view.phase == 'actions':
            t0 = time.perf_counter()
            world = inner._world(view)
            nt = fr.next_turn(world, view, seat, action)
            if nt is None:   # the served move is not a candidate kind: score the alternatives alone
                cands = [a for a in world.legal_actions(seat)
                         if a['type'] in fr.NEXT_KINDS + ('end_turn',) and a in view.actions]
                vals = fr.next_turn_values(world, view, seat, cands) if cands else []
                rec['next'] = {'served': None, 'best': max(vals) if vals else None, 'n': len(cands)}
            else:
                rec['next'] = {'served': nt['served'], 'best': nt['best'], 'n': nt['n'], 'best_action': nt['action']}
                if (variant is None and points >= fr.FINISH_POINTS
                        and nt['best'] > nt['served'] + fr.FINISH_MARGIN):
                    variant = nt['action']
            next_ms = 1000 * (time.perf_counter() - t0)
        rec['variant_action'] = variant
        rec['changed'] = variant is not None and variant != action
        rec['variant_extra_ms'] = round(rec['variant_exact_ms'] + (next_ms if points >= fr.FINISH_POINTS else 0), 2)
        rec['next_ms'] = round(next_ms, 2)
        self.records.append(rec)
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
            s.bridge = probe = Probe(s.bridge, table, config)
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
           'won': winner == me, 'final_turn': outcome['turns'], 'vp': outcome['vp'], 'actions': outcome['actions'],
           'truncated': winner is None and crash is None, 'rejected': sum(refused.values()), 'errors': errors,
           'fallbacks': fallbacks, 'crash': crash, 'seat_check': sorted(probe.seats_seen) == [rotation],
           'records': probe.records, 'robber': probe.robber, 'trades': probe.trades,
           'knight_turns': sorted(probe.knight_turns), 'turns': turns,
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


# ------------------------------------------------------------------------------------------------ analysis
def _q(values, qs=(.5, .9, .95, .99)):
    v = sorted(values)
    if not v:
        return {}
    return {f'p{int(q * 100)}': round(v[min(len(v) - 1, int(q * len(v)))], 4) for q in qs} | {
        'max': round(v[-1], 4), 'mean': round(sum(v) / len(v), 4), 'n': len(v)}


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def defence(row: dict) -> list[dict]:
    """Every opponent turn that starts with that opponent at >= 8 true points."""
    colors, me = row['colors'], row['color']
    seat_of = {c: i for i, c in enumerate(colors)}
    out = []
    turns = row['turns']
    for i, t in enumerate(turns):
        owner = t['owner']
        if owner == me or t['vp'][owner] < 8:
            continue
        ours = [u['turn'] for u in turns[:i] if u['owner'] == me]
        prev = max(ours) if ours else None
        theirs = [u['turn'] for u in turns[:i] if u['owner'] == owner]
        since = max(theirs) if theirs else -1
        leader = seat_of[owner]
        moves = [r for r in row['robber'] if prev is not None and r['turn'] == prev]
        on_best = [str(r['tile']) == str(r['best'].get(str(leader), r['best'].get(leader))) for r in moves]
        trades = [x for x in row['trades'] if x['owner'] == leader and since <= x['turn'] < t['turn']]
        won_now = row['winner'] == owner and row['final_turn'] == t['turn']
        out.append({'turn': t['turn'], 'leader_vp': t['vp'][owner], 'robber_moved': bool(moves),
                    'robber_on_leader_best': any(on_best), 'robber_targeted_public_leader':
                    any(r['leader'] == leader for r in moves), 'knight_available': prev in row['knight_turns'],
                    'leader_offers': len(trades), 'accepted_leader_trade': sum(x['action'] == 'accept_trade'
                                                                               for x in trades),
                    'leader_won_this_turn': won_now})
    return out


def summarize(rows: list[dict], margin: float = .05) -> dict:
    healthy = [r for r in rows if r.get('healthy')]
    recs = [(r, x) for r in healthy for x in r['records']]
    actions_recs = [(r, x) for r, x in recs if x['phase'] == 'actions']
    our_turns = sum(len({t['turn'] for t in r['turns'] if t['owner'] == r['color']}) for r in healthy)
    ge7_turns = sum(len({x['turn'] for x in r['records']}) for r in healthy)
    exact_turns = {}
    for r, x in recs:
        if x['exact']:
            exact_turns.setdefault((r['seed'], r['rotation'], x['turn']), r)
    missed = [k for k, r in exact_turns.items() if not (r['won'] and r['final_turn'] == k[2])]
    gaps7 = [x['next']['best'] - x['next']['served'] for _, x in actions_recs
             if x.get('next') and x['next']['served'] is not None and not x['exact']]
    gaps8 = [x['next']['best'] - x['next']['served'] for _, x in actions_recs
             if x.get('next') and x['next']['served'] is not None and not x['exact'] and x['points'] >= 8]
    changed_games = {(r['seed'], r['rotation']) for r, x in recs if x['changed']}
    # An exact-win line that only reorders a turn Release 15 won anyway changes no outcome ("cosmetic").
    material = [(r, x) for r, x in recs if x['changed'] and not (
        x['variant_exact'] and r['won'] and r['final_turn'] == x['turn'])]
    material_games = {(r['seed'], r['rotation']) for r, _ in material}
    cost = []
    for r in healthy:
        if r['won']:
            continue
        missed_here = [k for k in missed if k[:2] == (r['seed'], r['rotation'])]
        gap_turns = [x['turn'] for x in r['records'] if x.get('next') and x['next']['served'] is not None
                     and x['points'] >= 8 and x['next']['best'] > x['next']['served'] + margin]
        late = [t for t in gap_turns if r['final_turn'] - t <= 4]   # someone else won within one round
        if missed_here or late:
            cost.append({'seed': r['seed'], 'rotation': r['rotation'], 'missed_exact_turns': [k[2] for k in missed_here],
                         'gap_turns_within_a_round_of_the_end': late, 'winner': r['winner']})
    dfn = [d for r in healthy for d in defence(r)]
    lat = [x['variant_extra_ms'] for _, x in recs]
    base = [x['base_ms'] for _, x in recs]
    n_games = len(healthy)
    return {
        'games': len(rows), 'healthy': n_games, 'truncated': sum(bool(r.get('truncated')) for r in rows),
        'crashes': sum(bool(r.get('crash')) for r in rows), 'wins': sum(r['won'] for r in healthy),
        'win_rate': round(sum(r['won'] for r in healthy) / max(1, n_games), 4),
        'our_turns': our_turns, 'turns_with_ge7': ge7_turns,
        'ge7_turn_share': round(ge7_turns / max(1, our_turns), 4),
        'games_reaching_ge7': sum(bool(r['records']) for r in healthy),
        'decisions_ge7': len(recs), 'actions_decisions_ge7': len(actions_recs),
        'decisions_ge8': sum(x['points'] >= 8 for _, x in recs),
        'exact': {'decisions_found': sum(bool(x['exact']) for _, x in recs), 'turns_found': len(exact_turns),
                  'missed_turns': len(missed), 'missed': [list(k) for k in missed],
                  'audit_capped': sum(x['exact_capped'] for _, x in recs),
                  'variant_found': sum(x['variant_exact'] for _, x in recs),
                  'variant_missed_audit_found': sum(bool(x['exact']) and not x['variant_exact'] for _, x in recs),
                  'variant_capped': sum(x['variant_capped'] for _, x in recs),
                  'first_action_differs_from_r15': sum(bool(x['exact']) and x['exact'][0] != x['action']
                                                       for _, x in recs),
                  'audit_ms': _q([x['exact_ms'] for _, x in recs])},
        'next_turn_gap': {
            'ge7': _q(gaps7) | {'share_gt_.05': round(sum(g > .05 for g in gaps7) / max(1, len(gaps7)), 4),
                                'share_gt_.10': round(sum(g > .10 for g in gaps7) / max(1, len(gaps7)), 4),
                                'share_gt_.20': round(sum(g > .20 for g in gaps7) / max(1, len(gaps7)), 4),
                                'share_zero': round(sum(g <= 1e-12 for g in gaps7) / max(1, len(gaps7)), 4)},
            'ge8': _q(gaps8) | {'share_gt_.05': round(sum(g > .05 for g in gaps8) / max(1, len(gaps8)), 4),
                                'share_gt_.10': round(sum(g > .10 for g in gaps8) / max(1, len(gaps8)), 4),
                                'share_gt_.20': round(sum(g > .20 for g in gaps8) / max(1, len(gaps8)), 4)}},
        'plausible_cost': {'games': len(cost), 'losses': n_games - sum(r['won'] for r in healthy), 'rows': cost},
        'defence': {
            'opponent_turns_at_ge8': len(dfn), 'leader_won_that_turn': sum(d['leader_won_this_turn'] for d in dfn),
            'robber_moved_on_our_previous_turn': sum(d['robber_moved'] for d in dfn),
            'robber_on_leader_best_tile': sum(d['robber_on_leader_best'] for d in dfn),
            'robber_targeted_public_leader': sum(d['robber_targeted_public_leader'] for d in dfn),
            'knight_available_previous_turn': sum(d['knight_available'] for d in dfn),
            'turns_with_leader_offers': sum(d['leader_offers'] > 0 for d in dfn),
            'accepted_leader_trades': sum(d['accepted_leader_trade'] for d in dfn),
            'leader_won_after_robber_on_best': sum(d['leader_won_this_turn'] and d['robber_on_leader_best']
                                                   for d in dfn),
            'leader_won_after_no_robber_move': sum(d['leader_won_this_turn'] and not d['robber_moved'] for d in dfn),
            'leader_won_after_accepted_trade': sum(d['leader_won_this_turn'] and d['accepted_leader_trade'] > 0
                                                   for d in dfn)},
        'change_rate': {'seat_games_changed': len(changed_games), 'seat_games': n_games,
                        'rate': round(len(changed_games) / max(1, n_games), 4),
                        'wilson95': wilson(len(changed_games), n_games),
                        'changed_decisions': sum(x['changed'] for _, x in recs),
                        'material_seat_games': len(material_games),
                        'material_rate': round(len(material_games) / max(1, n_games), 4),
                        'material_wilson95': wilson(len(material_games), n_games),
                        'material_decisions': len(material),
                        'material_by_kind': {'exact': sum(bool(x['variant_exact']) for _, x in material),
                                             'next_turn': sum(not x['variant_exact'] for _, x in material)},
                        'by_kind': {'exact': sum(x['changed'] and bool(x['variant_exact']) for _, x in recs),
                                    'next_turn': sum(x['changed'] and not x['variant_exact'] for _, x in recs)}},
        'latency_ms': {'variant_extra_at_ge7': _q(lat), 'r15_choose_at_ge7': _q(base),
                       'variant_total_at_ge7': _q([a + b for a, b in zip(lat, base)])},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--boards', type=int, default=None, help='smoke only: fewer boards (never a receipt)')
    ap.add_argument('--analyze', action='store_true')
    args = ap.parse_args()
    if args.analyze:
        receipt = json.loads((args.out / 'receipt.json').read_text())
        rows = [json.loads(line) for line in (args.out / 'games.jsonl').read_text().splitlines()]
        print(json.dumps(summarize(rows, receipt['config']['finish_margin']), indent=1))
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
    boards = args.boards or boards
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
                    print(f'[{done}/{len(tasks)}] {time.monotonic() - start:.0f}s last {row.get("seconds")}s '
                          f'crash={row.get("crash")}', flush=True)
    if source_revision() != rev:
        raise SystemExit('source changed during the run')
    rows.sort(key=lambda r: (r['seed'], r['rotation']))
    summary = summarize(rows, config['finish_margin'])
    receipt = {'config': config, 'config_sha256': hashlib.sha256(args.config.read_bytes()).hexdigest(),
               'smoke': args.boards is not None, 'source': rev, 'backend': BACKEND,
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
