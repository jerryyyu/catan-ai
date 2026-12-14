"""Decision-parity audit of the OpenHex bridge on real games vs catanrl: bridge view vs native observation.

Each audited game is an archived arena game (``crl-arm`` of ``openhex-cardcount-r13-dev``: Release 13 on the
counted bridge, ``decide_counted``, against 3x catanrl-greedy) replayed from its seed and rotation exactly as
``tools/openhex/loss_attribution.play`` builds the arena table and seats. The replay is faithful when its action
log hashes to the archived ``action_trace_sha256``; a game that does not is excluded and counted.

Native lockstep. Beside the reference table runs the native engine on the mapped board
(``scripts/catanrl_value_rows.NativeTable``): after every accepted OpenHex action its events are applied as native
actions and the two states are compared (hands, pieces, development cards, deck, awards, robber, winner); any
difference is a lockstep failure of that game (recorded; the native comparison of that game stops).

At each decision of our seat (``SeatDriver`` -> bridge), three answers are computed from the same policy state:

* ``counted``: production itself (the strict ``CountedBridge``); its answer is played, nothing else is.
* ``native``: a copy of the policy taken just before the production call (same RNG state, same per-game
  memory such as offers made this turn; weights shared, not copied) asked on ``Observation.for_policy`` of a
  copy of the lockstep native game at the same position. The native actions are filtered to the bridge's
  OpenHex-allowed set (a rules restriction, not information). Decisions native play has no state for are built
  on the copy: a standing offer to us becomes the proposer's native ``offer_trade`` (or, for a counter-offer or
  an offer native refuses, the reconstruction's ``trade_offer``); at a discard, other seats' discards OpenHex
  already applied but native order still queues are applied first and our seat is put first.
* ``snapshot``: another copy asked through the pinned ``decide.Bridge`` (the hand snapshot; reference only).

The native view is the reference only; nothing of it reaches the played game. Inputs are compared on the first
view each path hands the policy: every ``Observation`` field (players seat-relative), the T13 graph features
(``graph_features``: node group and column), the history tokens (``history_ids``), the card-count estimates
(``resource_estimates``) and the tiles vector (``encode`` with the policy's ``_world``).

    uv run --group native --with numpy --with torch==2.15.0 python scripts/cython_run.py -- \\
        uv run --group native --with numpy --with torch==2.15.0 python scripts/openhex_parity_audit.py \\
        --index runs/parity-inputs/crl-arm.index.json --source runs/parity-inputs/crl-arm.source.json \\
        --seeds 16140000 50 --workers 2 --out runs/openhex-parity-audit-v1
    python scripts/openhex_parity_audit.py --analyze runs/openhex-parity-audit-v1/receipt.json
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import dataclasses
import hashlib
import json
import multiprocessing
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

KIND = 'openhex-parity-audit'
SCHEMA = 'openhex-parity-audit-v1'
COUNTED = 'plugin:tools.openhex.decide_counted:make_seat:checkpoints/u158'
KINDS = ('setup', 'roll', 'robber', 'steal', 'discard', 'trade_response', 'trade_confirm', 'trade_offer',
         'bank_trade', 'dev_buy', 'dev_play', 'free_roads', 'build', 'end_turn', 'other')
DIGEST_FILES = ('scripts/openhex_parity_audit.py', 'scripts/catanrl_value_rows.py', 'scripts/openhex_replay_rows.py',
                'tools/openhex/decide.py', 'tools/openhex/decide_counted.py', 'tools/openhex/counting.py',
                'tools/openhex/state.py', 'tools/openhex/client.py', 'tools/openhex/arena.py',
                'tools/openhex/loss_attribution.py', 'tools/openhex/catanrl.py', 'tools/openhex/catanrl_worker.py',
                'src/catan_ai/hybrid_serving.py', 'src/catan_ai/observation.py', 'src/catan_ai/engine.py',
                'src/catan_ai/_engine_py.py', 'src/catan_ai/unified_graph_features.py', 'src/catan_ai/encoding.py')
SCALARS = (int, float, str, bool, type(None))


# ------------------------------------------------------------------------------------------------ pure helpers
def decision_kind(decision: str | None, action: dict | None, offer: dict | None = None) -> str:
    """Report group of one decision from the decision name and production's engine action."""
    kind = (action or {}).get('type')
    if decision in ('setup_settlement', 'setup_road'):
        return 'setup'
    if decision == 'trade_response':
        return 'trade_confirm' if (offer or {}).get('counterTo') is not None else 'trade_response'
    if kind == 'play_development':
        return 'dev_play'
    if decision in ('robber', 'steal', 'discard', 'free_roads', 'roll'):
        return decision
    return {'offer_trade': 'trade_offer', 'bank_trade': 'bank_trade', 'buy_development': 'dev_buy',
            'build_settlement': 'build', 'build_city': 'build', 'build_road': 'build',
            'end_turn': 'end_turn'}.get(kind, 'other')


def comparable(answer: dict | None):
    """A decision answer in comparable form: engine action (+ knight robber move); discards as a multiset."""
    if answer is None:
        return None
    from tools.openhex.decide import normalized
    action = answer.get('engine_action')
    if action is None:
        return None
    action = normalized(dict(action))
    if action.get('type') == 'discard':
        action = {'type': 'discard', 'resources': {k: v for k, v in sorted(action['resources'].items()) if v}}
    out = {'action': json.loads(json.dumps(action, sort_keys=True, default=str))}
    if answer.get('robber_action') is not None:
        out['robber'] = normalized(dict(answer['robber_action']))
    return out


def clone_policy(policy):
    """Deep copy of a policy's mutable state (RNG, per-game memory) sharing its models and other objects."""
    memo = {}
    for value in vars(policy).values():
        if not isinstance(value, (random.Random, list, dict, set, tuple, *SCALARS)):
            memo[id(value)] = value   # networks, models, loaders: read-only during choose, shared
    return copy.deepcopy(policy, memo)


class Recorder:
    """Stands in for a policy and records every view it is asked on."""

    def __init__(self, inner):
        self.inner, self.views = inner, []

    def choose(self, view, seat):
        self.views.append(view)
        return self.inner.choose(view, seat)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _norm(value):
    if isinstance(value, dict):
        return {str(getattr(k, 'value', k)): _norm(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (set, frozenset)):
        return sorted((_norm(v) for v in value), key=lambda v: json.dumps(v, default=str))
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    return getattr(value, 'value', value)


def observation_diff(a, b) -> dict[str, list]:
    """Field -> [bridge, native] for every differing Observation field (players seat-relative; events and board
    are compared elsewhere; actions as key sets)."""
    from tools.openhex.decide import action_key
    out = {}
    for f in dataclasses.fields(a):
        name = f.name
        if name in ('events', 'board'):
            continue
        x, y = getattr(a, name), getattr(b, name)
        if name == 'actions':
            kx, ky = {action_key(v) for v in x}, {action_key(v) for v in y}
            if kx != ky:
                out['actions'] = [sorted(kx - ky)[:4], sorted(ky - kx)[:4]]
            continue
        if name == 'players':
            for s in range(len(x)):
                rel = 'me' if s == a.seat else f'opp{(s - a.seat) % len(x)}'
                for pf in dataclasses.fields(x[s]):
                    px, py = _norm(getattr(x[s], pf.name)), _norm(getattr(y[s], pf.name))
                    if px != py:
                        out[f'{rel}.{pf.name}'] = [px, py]
            continue
        if name == 'discard_remaining':
            if dict(x) != dict(y):
                out[name] = [_norm(x), _norm(y)]
            elif list(x) != list(y):
                out['discard_remaining.order'] = [list(x), list(y)]
            continue
        nx, ny = _norm(x), _norm(y)
        if nx != ny:
            out[name] = [nx, ny]
    return out


def graph_group(row: int) -> str:
    from catan_ai.unified_graph_features import EDGE_START, GLOBAL, PLAYER_START, VERTEX_START
    if row < VERTEX_START:
        return 'hex'
    if row < EDGE_START:
        return 'vertex'
    if row < PLAYER_START:
        return 'edge'
    if row < GLOBAL:
        return f'player{row - PLAYER_START}'
    return 'global'


def input_diff(bridge_view, native_view, world_of) -> dict:
    """Differences of the encoded inputs: observation fields, graph cells, history, estimates, tiles indices."""
    from catan_ai.card_planner import resource_estimates
    from catan_ai.unified_graph_features import graph_features
    from catan_ai.unified_history import history_ids
    out = {'obs': observation_diff(bridge_view, native_view)}
    ga, gb = graph_features(bridge_view), graph_features(native_view)
    cells = sorted({f'{graph_group(r)}[{c}]' for r, (ra, rb) in enumerate(zip(ga, gb))
                    for c, (x, y) in enumerate(zip(ra, rb)) if x != y})
    if cells:
        out['graph'] = cells
    ha, hb = history_ids(bridge_view.events, bridge_view.seat), history_ids(native_view.events, native_view.seat)
    if _norm(ha) != _norm(hb):
        first = next((i for i, (x, y) in enumerate(zip(ha, hb)) if _norm(x) != _norm(y)), min(len(ha), len(hb)))
        out['history'] = {'len': [len(ha), len(hb)], 'first': first,
                          'tokens': [_norm(ha[first:first + 2]), _norm(hb[first:first + 2])]}
    ea, eb = _norm(resource_estimates(bridge_view.events)), _norm(resource_estimates(native_view.events))
    gap = max((abs(float(x) - float(y)) for sa, sb in zip(ea, eb) for x, y in zip(sa.values(), sb.values())),
              default=0.0)
    if gap > 1e-9:
        out['estimates'] = {'max_abs': round(gap, 6), 'values': [ea, eb]}
    ev = event_diff(bridge_view.events, native_view.events)
    if ev:
        out['events'] = ev
    if world_of is not None:
        from catan_ai.encoding import encode
        xa = list(encode(bridge_view, world_of(bridge_view)))
        xb = list(encode(native_view, world_of(native_view)))
        idx = [i for i, (x, y) in enumerate(zip(xa, xb)) if abs(float(x) - float(y)) > 1e-9]
        if idx or len(xa) != len(xb):
            out['tiles'] = idx[:24]
    if not out['obs']:
        del out['obs']
    return out


TRADE_EVENTS = frozenset({'offer_trade', 'accept_trade', 'reject_trade', 'settle', 'cancel_trade'})
EVENT_META = ('turn', 'phase', 'public_points', 'turn_owner', 'rolled', 'counts')


def event_diff(a, b) -> dict | None:
    """How two event histories differ: trade negotiation events (OpenHex broadcasts offers and answers; native
    has one recipient offer and its answer) vs the rest, plus per-event metadata on the non-trade events."""
    if a == b:
        return None
    def core(events):
        return [e for e in events if e['action']['type'] not in TRADE_EVENTS]
    def key(e):
        action = e['action'] if e['action']['type'] != 'discard' else {'type': 'discard'}
        return json.dumps([e['seat'], action], sort_keys=True, default=str)
    ca, cb = core(a), core(b)
    out = {'trade': Counter(e['action']['type'] for e in a if e['action']['type'] in TRADE_EVENTS)
           != Counter(e['action']['type'] for e in b if e['action']['type'] in TRADE_EVENTS)
           or [key(e) for e in a if e['action']['type'] in TRADE_EVENTS]
           != [key(e) for e in b if e['action']['type'] in TRADE_EVENTS]}
    ka, kb = [key(e) for e in ca], [key(e) for e in cb]
    if ka != kb:
        first = next((i for i, (x, y) in enumerate(zip(ka, kb)) if x != y), min(len(ka), len(kb)))
        out['core'] = {'len': [len(ka), len(kb)], 'first': first, 'at': [ka[first:first + 2], kb[first:first + 2]]}
    else:
        meta = sorted({m for x, y in zip(ca, cb) for m in EVENT_META if _norm(x.get(m)) != _norm(y.get(m))})
        if meta:
            out['meta'] = meta
    return out


def diff_fields(diff: dict) -> list[str]:
    """Flat field names of an input diff (the attribution key of a mismatch class)."""
    names = [f'obs.{k}' for k in (diff.get('obs') or {})]
    names += [f'graph.{c}' for c in diff.get('graph') or ()]
    names += [k for k in ('history', 'estimates') if k in diff]
    ev = diff.get('events') or {}
    names += [f'events.{k}' for k in ('trade', 'core') if ev.get(k)]
    names += [f'events.meta.{m}' for m in ev.get('meta') or ()]
    if 'tiles' in diff:
        names.append('tiles')
    return names


def transplant(native_view, bridge_view, field: str):
    """``native_view`` with one differing input (an ``observation_diff`` key, or ``events``) taken from the bridge."""
    from dataclasses import replace
    name = field.split('.', 1)[0] if not field.startswith(('me.', 'opp')) else field
    if field == 'discard_remaining.order':
        name = 'discard_remaining'
    if field.startswith(('me.', 'opp')):
        rel, attr = field.split('.', 1)
        n = len(native_view.players)
        s = native_view.seat if rel == 'me' else (native_view.seat + int(rel[3:])) % n
        players = list(native_view.players)
        players[s] = replace(players[s], **{attr: getattr(bridge_view.players[s], attr)})
        return replace(native_view, players=tuple(players))
    return replace(native_view, **{name: getattr(bridge_view, name)})


def meta_fixed_events(bridge_events, native_events):
    """The counted history with the native per-event metadata (turn, phase, public points, turn owner, counts):
    non-trade events align one to one when their (seat, action) sequences agree (else None); a trade negotiation
    event takes the metadata of the core event before it. Isolates metadata from the trade-event structure."""
    core_n = [e for e in native_events if e['action']['type'] not in TRADE_EVENTS]
    core_b = [e for e in bridge_events if e['action']['type'] not in TRADE_EVENTS]
    if len(core_n) != len(core_b) or any(x['seat'] != y['seat'] for x, y in zip(core_n, core_b)):
        return None
    out, k, last = [], 0, None
    for e in bridge_events:
        if e['action']['type'] in TRADE_EVENTS:
            src = last
        else:
            src = last = core_n[k]
            k += 1
        meta = {m: src[m] for m in EVENT_META if src is not None and m in src and m != 'counts'}
        out.append({**e, **meta})
    return tuple(out)


def ablate(native_view, bridge_view, seat: int, policy, target, fields: list[str]) -> dict:
    """Which single transplanted input (bridge -> native view) makes a copy of ``policy`` choose ``target``;
    ``all`` transplants every differing input at once (does the input difference explain the mismatch?)."""
    from tools.openhex.decide import normalized
    out = {}
    for field in [*fields, 'all']:
        view = native_view
        try:
            for f in (fields if field == 'all' else [field]):
                view = transplant(view, bridge_view, f)
            out[field] = normalized(clone_policy(policy).choose(view, seat)) == target
        except Exception as exc:  # noqa: BLE001
            out[field] = f'{type(exc).__name__}: {exc}'[:120]
    if 'events' in fields:
        from dataclasses import replace
        fixed = meta_fixed_events(bridge_view.events, native_view.events)
        if fixed is not None:
            # counted history with native metadata: True = still production's choice (trade structure explains it)
            out['events_meta_fixed'] = normalized(clone_policy(policy).choose(
                replace(native_view, events=fixed), seat)) == target
    return out


# ------------------------------------------------------------------------------------------------ native lockstep
class Lockstep:
    """The native engine kept equal to the reference table after every accepted action."""

    def __init__(self, table):
        from scripts.catanrl_value_rows import NativeTable
        board = table._to_json(table.board)
        self.native = NativeTable({'board': board, 'turnOrder': table.colors})
        self.table, self.cursor, self.error, self.actions = table, 0, None, 0

    def after_submit(self) -> None:
        if self.error is not None:
            return
        from scripts.catanrl_value_rows import NativeReplayError
        events = self.table._events
        new, self.cursor = events[self.cursor:], len(events)
        try:
            for e in new:
                self.native.event(e, lambda seat: None)
            self.native.compare(self.table._to_json(self.table.state))
            self.actions += 1
        except (NativeReplayError, KeyError, ValueError) as exc:
            self.error = {'after_action': len(self.table.log) - 1, 'events': [e['type'] for e in new][:6],
                          'error': f'{type(exc).__name__}: {exc}'[:400]}

    def position(self, seat: int, decision: str, offer: dict | None):
        """(native game copy at our decision, how it was built) or (None, reason)."""
        g = self.native.game.clone(copy_events=True)
        how = 'lockstep'
        if decision == 'trade_response':
            give = {_engine_resource(r): int(n) for r, n in offer['offering'].items() if n}
            receive = {_engine_resource(r): int(n) for r, n in offer['requesting'].items() if n}
            owner = self.native.seat(offer['proposer'])
            try:
                g.apply(owner, {'type': 'offer_trade', 'recipient': seat, 'give': give, 'receive': receive})
                how = 'native_offer'
            except Exception:  # noqa: BLE001 (a counter-offer, or an offer native refuses: set it as reconstructed)
                g.phase, g.current = 'trade_response', seat
                g.trade_offer = {'owner': owner, 'recipient': seat, 'give': give, 'receive': receive}
                how = 'set_offer'
        elif decision == 'discard':
            queued = {s: list(v) for s, v in self.native.discards.items() if v}
            for s, cards in queued.items():
                if s == seat:
                    continue
                g.current = s
                for card in cards:
                    g.apply(s, {'type': 'discard', 'resource': card})
                how = 'drained_queue'
            if g.phase != 'discard' or seat not in g.discard_remaining:
                return None, f'native phase {g.phase} owes {dict(g.discard_remaining)}'
            g.discard_remaining = {seat: g.discard_remaining[seat],
                                   **{s: n for s, n in g.discard_remaining.items() if s != seat}}
            g.current = seat
        want = {'setup_settlement': 'setup_settlement', 'setup_road': 'setup_road', 'roll': 'roll',
                'actions': 'actions', 'robber': 'robber', 'steal': 'steal', 'discard': 'discard',
                'free_roads': 'free_roads', 'trade_response': 'trade_response'}.get(decision)
        if g.phase != want or g.current != seat:
            return None, f'native at {g.phase}/seat {g.current}, OpenHex asks {decision} of seat {seat}'
        return g, how


def _engine_resource(name: str) -> str:
    from tools.openhex.board import RESOURCE
    return RESOURCE[name].value


def native_decide(g, seat: int, decision: str, policy, allowed_keys: set[str] | None):
    """(answer like a bridge reply, [views]) of ``policy`` on the native game copy ``g`` (mutated)."""
    from dataclasses import replace

    from catan_ai.observation import Observation
    from tools.openhex.decide import action_key, normalized
    views = []
    if decision == 'discard':
        chosen = {}
        while g.phase == 'discard' and seat in g.discard_remaining:
            g.current = seat
            view = Observation.for_policy(g, seat, policy)
            views.append(view)
            action = policy.choose(view, seat)
            chosen[action['resource']] = chosen.get(action['resource'], 0) + 1
            g.apply(seat, action)
        return {'engine_action': {'type': 'discard', 'resources': chosen}}, views
    view = Observation.for_policy(g, seat, policy)
    native_keys = {action_key(a) for a in view.actions}
    if allowed_keys is not None:
        view = replace(view, actions=tuple(a for a in view.actions if action_key(a) in allowed_keys))
    views.append(view)
    action = normalized(policy.choose(view, seat))
    answer = {'engine_action': action, 'native_only': sorted(native_keys - (allowed_keys or native_keys))[:4]}
    if action.get('type') == 'play_development' and action.get('card') == 'knight':
        g.apply(seat, action)
        if g.phase == 'finished':   # Largest Army won on the knight; OpenHex still moves the robber (as the bridge)
            g.winner, g.phase = None, 'robber'
        if g.phase == 'robber':
            sub = Observation.for_policy(g, seat, policy)
            views.append(sub)
            answer['robber_action'] = normalized(policy.choose(sub, seat))
    return answer, views


# ------------------------------------------------------------------------------------------------ the probe
class AuditProbe:
    """Wraps our seat's ``CountedBridge``: plays production's answer, records native and snapshot answers."""

    def __init__(self, bridge, table, lock: Lockstep, *, snapshot: bool = True):
        self.bridge, self.table, self.lock, self.snapshot = bridge, table, lock, snapshot
        self.index = 0
        self.records: list[dict] = []
        self.world_policy = None

    def __getattr__(self, name):
        return getattr(self.bridge, name)

    def decide(self, state, me, board, **kw):
        from tools.openhex.decide import Bridge, action_key
        game_id = kw['game_id']
        counted = self.bridge.policy_for(game_id)
        inner = counted.inner
        if self.world_policy is None:
            self.world_policy = clone_policy(inner)
        native_policy, snap_policy, spare = clone_policy(inner), clone_policy(inner), clone_policy(inner)
        recorder = Recorder(inner)
        counted.inner = recorder
        try:
            reply = self.bridge.decide(state, me, board, **kw)
        finally:
            counted.inner = inner
        i, self.index = self.index, self.index + 1
        decision, offer = reply.get('decision') or kw.get('decision'), kw.get('offer')
        rec = {'index': i, 'decision': decision, 'turn': state.get('turnNumber'), 'log_len': len(self.table.log),
               'kind': decision_kind(decision, reply.get('engine_action'), offer),
               'counted': comparable(reply), 'fallback': reply.get('fallback'),
               'counting': (reply.get('card_counting') or {}).get('fallback')}
        if self.snapshot:
            try:
                snap = Bridge(factory=lambda _seed: snap_policy).decide(state, me, board, **kw)
                rec['snapshot'] = comparable(snap)
            except Exception as exc:  # noqa: BLE001
                rec['snapshot_error'] = f'{type(exc).__name__}: {exc}'[:300]
        if self.lock.error is not None:
            rec['native_status'] = 'lockstep_failed'
        else:
            try:
                seat = self.lock.native.seat(me)
                g, how = self.lock.position(seat, decision, offer)
                if g is None:
                    rec['native_status'], rec['native_reason'] = 'no_position', how
                else:
                    views = recorder.views
                    allowed = None if decision == 'discard' or not views else {action_key(a) for a in views[0].actions}
                    answer, nviews = native_decide(g, seat, decision, native_policy, allowed)
                    rec['native'] = comparable(answer)
                    rec['native_status'], rec['native_built'] = 'ok', how
                    if answer.get('native_only'):
                        rec['native_only_actions'] = answer['native_only']
                    if views and nviews:
                        world = getattr(self.world_policy, '_world', None)
                        rec['inputs'] = input_diff(views[0], nviews[0], world)
                        target = (reply.get('engine_action') or {})
                        if comparable(answer) != rec['counted'] and decision != 'discard':
                            fields = list((rec['inputs'].get('obs') or {}))
                            if views[0].events != nviews[0].events:
                                fields.append('events')
                            rec['ablation'] = ablate(nviews[0], views[0], seat, spare,
                                                     comparable({'engine_action': target})['action'], fields)
            except Exception as exc:  # noqa: BLE001 (an audit failure never touches the played game)
                rec['native_status'] = 'error'
                rec['native_reason'] = f'{type(exc).__name__}: {exc}'[:300]
        if rec.get('native_status') == 'ok':
            rec['match'] = rec['counted'] == rec['native']
            if 'snapshot' in rec:
                rec['snapshot_match'] = rec['snapshot'] == rec['native']
        self.records.append(rec)
        return reply


def play_audit(seed: int, rotation: int, opponents: list[str], candidate: str = COUNTED, max_actions: int = 5000,
               snapshot: bool = True) -> dict:
    """One archived game replayed with the audit probe on our seat (``loss_attribution.play``'s table)."""
    from tools.openhex import arena
    from tools.openhex.client import LocalTable, SeatDriver
    t0 = time.perf_counter()
    specs = [candidate, *opponents]
    table = LocalTable(seed, max_actions=max_actions)
    colors = table.colors
    table.client(colors[0]).enable_events()
    lock = Lockstep(table)
    refused = dict.fromkeys(colors, 0)
    submit = table.submit

    def lockstep_submit(color, action):
        result = submit(color, action)
        if result['success']:
            lock.after_submit()
        else:
            refused[color] += 1
        return result
    table.submit = lockstep_submit
    by_position = arena.seat_assignment(specs, rotation)
    seats, probe = {}, None
    for position, color in enumerate(colors):
        slot = (position - rotation) % 4
        seat = arena.make_seat(by_position[position], table, color, arena.participant_seed(seed, rotation, slot),
                               f'arena-{seed}-r{rotation}-{color}')
        if position == rotation:
            seat.bridge = probe = AuditProbe(seat.bridge, table, lock, snapshot=snapshot)
        table.seats[color] = seats[color] = seat
    crash = None
    try:
        outcome = table.play()
    except Exception as exc:  # noqa: BLE001
        crash = f'{type(exc).__name__}: {exc}'[:500]
        outcome = {'winner': None, 'vp': {c.value: table.state.compute_vp(c) for c in table.state.turn_order}}
    errors = 0
    for color in colors:
        seat = seats[color]
        if isinstance(seat, SeatDriver):
            errors += seat.stats.get('errors', 0)
            seat.bridge.end_game(seat.game_id)
        else:
            errors += int((getattr(seat, 'stats', None) or {}).get('errors', 0))
            try:
                seat.close()
            except Exception as exc:  # noqa: BLE001
                crash = crash or f'{type(exc).__name__}: {exc}'[:500]
    me = colors[rotation]
    trace = hashlib.sha256(json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'seed': seed, 'rotation': rotation, 'color': me, 'won': outcome['winner'] == me,
            'action_trace_sha256': trace, 'rejected': sum(refused.values()), 'errors': errors, 'crash': crash,
            'lockstep': {'actions': lock.actions, 'error': lock.error}, 'decisions': probe.records,
            'seconds': round(time.perf_counter() - t0, 3)}


# ------------------------------------------------------------------------------------------------ analysis
def analyze(receipt: dict, examples: int = 3) -> dict:
    """Coverage, match table by kind, mismatch classes (kind x differing inputs) and input-difference rates."""
    games = receipt['games']
    faithful = [g for g in games if g.get('faithful')]
    table, classes, inputs, statuses, built = {}, {}, {}, Counter(), Counter()
    for g in faithful:
        for r in g['decisions']:
            statuses[r.get('native_status')] += 1
            if r.get('native_status') != 'ok':
                continue
            built[r.get('native_built')] += 1
            row = table.setdefault(r['kind'], {'decisions': 0, 'counted_match': 0, 'snapshot_n': 0,
                                               'snapshot_match': 0, 'inputs_differ': 0})
            row['decisions'] += 1
            row['counted_match'] += r['match']
            if 'snapshot_match' in r:
                row['snapshot_n'] += 1
                row['snapshot_match'] += r['snapshot_match']
            fields = diff_fields(r.get('inputs') or {})
            row['inputs_differ'] += bool(fields)
            for f in fields:
                inputs.setdefault(r['kind'], Counter())[f] += 1
            if not r['match']:
                key = f'{r["kind"]} | ' + (', '.join(fields) if fields else 'inputs equal')
                c = classes.setdefault(key, {'count': 0, 'examples': []})
                c['count'] += 1
                c.setdefault('ablation', Counter())
                for f, flipped in (r.get('ablation') or {}).items():
                    if flipped is True:
                        c['ablation'][f] += 1
                if len(c['examples']) < examples:
                    c['examples'].append({'seed': g['seed'], 'rotation': g['rotation'], 'index': r['index'],
                                          'decision': r['decision'], 'turn': r['turn'], 'counted': r['counted'],
                                          'native': r['native'], 'snapshot': r.get('snapshot'),
                                          'inputs': r.get('inputs'), 'ablation': r.get('ablation')})
    for row in table.values():
        row['counted_rate'] = round(row['counted_match'] / row['decisions'], 4)
        row['snapshot_rate'] = round(row['snapshot_match'] / row['snapshot_n'], 4) if row['snapshot_n'] else None
    total = {k: sum(r[k] for r in table.values()) for k in ('decisions', 'counted_match', 'snapshot_n',
                                                            'snapshot_match', 'inputs_differ')}
    return {'coverage': {'games': len(games), 'faithful': len(faithful),
                         'unfaithful': [(g['seed'], g['rotation']) for g in games if not g.get('faithful')],
                         'lockstep_failures': [{'seed': g['seed'], 'rotation': g['rotation'], **g['lockstep']['error']}
                                               for g in games if (g.get('lockstep') or {}).get('error')],
                         'native_status': dict(statuses), 'native_built': dict(built)},
            'total': total,
            'by_kind': {k: table[k] for k in KINDS if k in table},
            'mismatch_classes': dict(sorted(classes.items(), key=lambda kv: -kv[1]['count'])),
            'input_differences': {k: dict(inputs[k].most_common(12)) for k in KINDS if k in inputs}}


# ------------------------------------------------------------------------------------------------ driver
def provenance() -> dict:
    from tools.openhex.arena import source_revision
    out = source_revision()
    out['files'] = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in DIGEST_FILES if (ROOT / p).exists()}
    out['tree'] = subprocess.run(['git', 'rev-parse', 'HEAD^{tree}'], cwd=ROOT, capture_output=True,
                                 text=True).stdout.strip()
    return out


def tasks_for(index: dict, first: int, count: int) -> list[dict]:
    want = range(first, first + count)
    rows = [g for g in index['per_game'] if g['seed'] in want]
    return [{'seed': g['seed'], 'rotation': g['rotation'], 'expected': g['action_trace_sha256'],
             'opponents': index['matchup']['opponents'], 'candidate': index['matchup']['candidate'],
             'max_actions': index['max_actions']} for g in sorted(rows, key=lambda g: (g['seed'], g['rotation']))]


def _task(task: dict) -> dict:
    try:
        row = play_audit(task['seed'], task['rotation'], task['opponents'], task['candidate'], task['max_actions'])
    except Exception as exc:  # noqa: BLE001
        row = {'seed': task['seed'], 'rotation': task['rotation'], 'crash': f'{type(exc).__name__}: {exc}'[:500],
               'decisions': [], 'lockstep': {'error': None}}
    row['expected_trace'] = task['expected']
    row['faithful'] = row.get('action_trace_sha256') == task['expected'] and not row.get('crash')
    return row


def run(tasks: list[dict], workers: int, log=None) -> list[dict]:
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'
    try:
        from scripts._worker_env import single_thread_blas
        out = [None] * len(tasks)
        with single_thread_blas(workers), concurrent.futures.ProcessPoolExecutor(
                max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(_task, t): i for i, t in enumerate(tasks)}
            for done, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                out[futures[fut]] = row = fut.result()
                if log:
                    ok = sum(1 for r in row['decisions'] if r.get('match'))
                    n = sum(1 for r in row['decisions'] if r.get('native_status') == 'ok')
                    log(f'[{done}/{len(tasks)}] seed {row["seed"]} r{row["rotation"]} faithful={row["faithful"]} '
                        f'lockstep_error={bool(row["lockstep"]["error"])} match {ok}/{n} {row.get("seconds")}s')
        return out
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--index', type=Path, help='per-game index of the archived receipt (seed, rotation, trace)')
    parser.add_argument('--source', type=Path, help='where the index came from (path and SHA-256 of the receipt)')
    parser.add_argument('--seeds', type=int, nargs=2, metavar=('FIRST', 'COUNT'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--limit', type=int, help='first N games only (a smoke)')
    parser.add_argument('--games-from', type=Path, help='only the games with a counted mismatch in this receipt')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--analyze', type=Path)
    args = parser.parse_args(argv)
    if args.analyze:
        print(json.dumps(analyze(json.loads(args.analyze.read_text())), indent=1, default=str))
        return 0
    receipt_path = args.out / 'receipt.json'
    if receipt_path.exists():
        print(f'refused: {receipt_path} exists', file=sys.stderr)
        return 3
    raw = args.index.read_bytes()
    index = json.loads(raw)
    if index['matchup']['candidate'] != COUNTED:
        raise ValueError('the audit replays games of the counted Release 13 seat')
    from catan_ai.engine import BACKEND
    from scripts.openhex_build import verify
    from tools.openhex import catanrl
    start = provenance()
    pinned = verify()
    if pinned['commit'] != index['openhex']['commit']:
        raise ValueError('reference engine differs from the archived run')
    crl = catanrl.probe('openhex-v2-tight-batch')
    tasks = tasks_for(index, *args.seeds)[:args.limit] if args.limit else tasks_for(index, *args.seeds)
    if args.games_from:
        prior = json.loads(args.games_from.read_text())
        keep = {(g['seed'], g['rotation']) for g in prior['games']
                if any(d.get('match') is False for d in g['decisions'])}
        tasks = [t for t in tasks if (t['seed'], t['rotation']) in keep]
    started = time.time()
    games = run(tasks, args.workers, log=lambda m: print(m, file=sys.stderr, flush=True))
    elapsed = time.time() - started
    end = provenance()
    receipt = {'kind': KIND, 'schema': SCHEMA, 'index_sha256': hashlib.sha256(raw).hexdigest(),
               'archived': json.loads(args.source.read_text()) if args.source else None,
               'archived_source': index['source'], 'seeds': args.seeds, 'limit': args.limit,
               'games_from': str(args.games_from) if args.games_from else None,
               'provenance_start': start, 'provenance_end': end, 'unchanged': start == end,
               'openhex': pinned, 'catanrl': crl, 'engine_backend': BACKEND, 'python_hash_seed': '0',
               'workers': args.workers, 'elapsed_s': round(elapsed, 2), 'games': games}
    receipt['analysis'] = analyze(receipt)
    args.out.mkdir(parents=True, exist_ok=True)
    tmp = receipt_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(receipt, indent=1, default=str) + '\n')
    os.link(tmp, receipt_path)
    tmp.unlink()
    a = receipt['analysis']
    print(json.dumps({'coverage': a['coverage'], 'total': a['total'], 'by_kind': a['by_kind']}, indent=1, default=str))
    return 0 if start == end and not a['coverage']['unfaithful'] else 1


if __name__ == '__main__':
    sys.exit(main())
