"""Loss attribution vs catanrl in the OpenHex arena: where does production lose to catanrl-greedy?

One *trunk* is an arena game of our candidate (``ours:<policy>``) in one seat against three catanrl seats, on the
pinned reference engine (``client.LocalTable``), exactly ``arena.play_game``'s table and seats. At every decision
of ours the trunk also asks a *shadow* catanrl seat what catanrl would play in our seat, then plays our action as
usual. The shadow is a fresh upstream ``OpenHexSeat`` for our color (worker key ``local-<slot-0 seed>-<color>``, the
game id a catanrl seat in our slot would use), built from our seat's filtered view and our seat's filtered event
stream from the first event (``LocalClient.get_state``/``get_events``: only public and our own information), asked
for one plan, and closed again. It never submits; the trunk's table, opponents and RNG are untouched by it.

Forks. A decision where the shadow's first action differs from ours is a disagreement. After the trunk, up to
``per_bucket`` disagreements per bucket and ``max_forks`` per trunk are drawn (seeded by the trunk), and each is
replayed as branch B: a fresh table on the same seed with fresh seats (same participant seeds, so the same
catanrl keys and our policy seed), every seat playing live, our seat's decision ``index`` overridden with the
shadow's action, everything after it played by our policy again. Branch A is our own action, which is the trunk
continuation. The OpenHex engine has no clone, and the catanrl seat state lives in a separate upstream process
(replay, standing offers, a virtual clock per game), so a fork is a deterministic re-play from the first move,
not a copy; both branches therefore share the engine RNG stream (``random.Random(seed * 7919 + 1)``: dice,
steals, the development deck) and the opponents' state up to the fork. Fidelity checks (fail closed):

* every branch's action log up to the fork equals the trunk's (``prefix_sha256``);
* ``replay_a``: branch A replayed through the override path ends with the trunk's ``action_trace_sha256``;
* ``replay_plain``: the trunk replayed without the shadow probe ends with the same trace;
* no rejected action, bridge error, crash or audit failure in any trunk or branch (the #410 placeholder-winner
  handling of the catanrl worker is kept: a shadow that stands aside is a declared placeholder gap);
* no shadow error (a failed query or a replay mismatch) and no missing answer (``answer_status``).

catanrl chooses its steal victim together with its robber hex, so after our robber move the shadow seat stays
open and answers the steal itself when its hex was ours; a steal after another hex or after our knight has no
catanrl answer (``unpaired``, excluded from the rates). Decisions without a catanrl answer are not counted.

Buckets (``bucket``): setup, robber (move or steal), discard, trade (responses, offers, bank trades), dev (buy or
play, free roads), build_stop (builds and end turn), roll (a plain roll), other.
"""
from __future__ import annotations

import hashlib
import json
import random
import time

from . import arena

DEV_TYPES = frozenset({'buyDevCard', 'playKnight', 'playRoadBuilding', 'playMonopoly', 'playYearOfPlenty'})
TRADE_TYPES = frozenset({'proposeTrade', 'tradeWithBank', 'acceptTrade', 'rejectTrade', 'confirmTrade',
                         'cancelTrade'})
BUILD_STOP_TYPES = frozenset({'buildRoad', 'buildSettlement', 'buildCity', 'endTurn'})
BUCKETS = ('setup', 'robber', 'discard', 'trade', 'dev', 'build_stop', 'roll', 'other')
CATANRL_SPEC = 'plugin:tools.openhex.catanrl:make:openhex-v2-tight-batch'


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def canonical(action: dict | None):
    """A comparable form of an OpenHex API action (parsed by the reference codec, roads unordered)."""
    if action is None:
        return None
    from openhex.json_codec import _action_from_json, _action_to_json, normalize_action_fields, \
        resolve_action_indices
    d = resolve_action_indices(normalize_action_fields(dict(action)))
    d['player'] = 'red'
    out = _action_to_json(_action_from_json(d))
    out.pop('player', None)
    if isinstance(out.get('vertices'), list):
        out['vertices'] = sorted(out['vertices'], key=lambda v: json.dumps(v, sort_keys=True))
    return json.loads(json.dumps(out, sort_keys=True, default=str))


def bucket(decision: str, ours: dict | None, crl: dict | None) -> str:
    kinds = {a.get('type') for a in (ours, crl) if a}
    if decision in ('setup_settlement', 'setup_road'):
        return 'setup'
    if decision in ('robber', 'steal'):
        return 'dev' if 'playKnight' in kinds else 'robber'
    if decision == 'discard':
        return 'discard'
    if decision == 'trade_response':
        return 'trade'
    if decision == 'free_roads':
        return 'dev'
    if kinds & DEV_TYPES:
        return 'dev'
    if kinds & TRADE_TYPES:
        return 'trade'
    if decision == 'roll':
        return 'roll'
    if kinds and kinds <= BUILD_STOP_TYPES:
        return 'build_stop'
    return 'other'


class Shadow:
    """Asks catanrl (a fresh upstream seat per question) what it would play in our seat, from our view only."""

    def __init__(self, client, color: str, game_seed: int, variant: str):
        from .catanrl import runtime
        self.client, self.color, self.variant = client, color, variant
        self.key = f'local-{game_seed}-{color}'
        self.worker = runtime(variant)
        self.board = None

    def ask(self, decision: str, offer: dict | None, keep: bool = False) -> dict:
        """catanrl's first action now; ``keep`` leaves the seat open for the next question (a robber move's steal)."""
        reply = self.client.get_state(self.key)
        state = reply['state']
        if reply.get('your_color') != self.color:
            raise RuntimeError('shadow view is not our seat view')
        if self.board is None:
            self.board = self.client.get_board(self.key)['board']
        state['board'].update(tiles=self.board['tiles'], ports=self.board['ports'])
        events = self.client.get_events(-1)
        t0 = time.perf_counter()
        try:
            result = self.worker.call({'op': 'step', 'id': self.key, 'color': self.color, 'state': state,
                                       'events': events, 'sent': []})
        except RuntimeError as exc:
            out = {'action': None, 'error': str(exc)[:300]}
        else:
            actions = result['actions']
            if decision == 'trade_response' and offer is not None:
                actions = [a for a in actions if a.get('tradeId') == offer.get('tradeId')] or actions
            out = {'action': actions[0] if actions else None, 'n_actions': len(actions)}
            if 'placeholder_winner' in result:  # stood aside (#410); an action is mandatory_move (#440), not Greedy
                out['placeholder_winner'] = result['placeholder_winner']
                out['placeholder_fallbacks'] = result.get('placeholder_fallbacks', 0)
            if result.get('replay_mismatches'):
                out['error'] = 'replay mismatch'
        finally:
            if not keep:
                self.close()
        out['ms'] = round(1000 * (time.perf_counter() - t0), 2)
        return out

    def close(self) -> None:
        try:
            self.worker.call({'op': 'close', 'id': self.key})
        except (RuntimeError, KeyError):
            pass


class Probe:
    """Wraps our seat's bridge: records every decision; in the trunk asks the shadow; in a branch overrides one."""

    def __init__(self, bridge, table, color: str, *, shadow: Shadow | None = None, override: dict | None = None):
        self.bridge, self.table, self.color = bridge, table, color
        self.shadow, self.override = shadow, override
        self.index = 0
        self.held = None   # an open shadow seat after our robber move: True when its hex was ours
        self.records: list[dict] = []
        self.override_applied = None

    def __getattr__(self, name):  # diagnostics, reply_fallbacks, end_game, ...
        return getattr(self.bridge, name)

    def _ask(self, decision, offer, ours):
        """The shadow's answer. catanrl picks its steal victim with its robber move (``OpenHexSeat.victim``), so
        after a robber move of ours the shadow seat stays open and answers the steal itself when it had chosen the
        same hex; a steal after a different hex, or after our knight, has no catanrl answer (``unpaired``)."""
        held, self.held = self.held, None
        if decision == 'steal':
            if held is None or not held:
                if held is not None:
                    self.shadow.close()
                return {'action': None, 'unpaired': 'after a knight' if held is None else 'after another hex'}
            return self.shadow.ask(decision, offer)
        if held is not None:
            self.shadow.close()
        if decision == 'robber' and (ours or {}).get('type') == 'moveRobber':
            ask = self.shadow.ask(decision, offer, keep=True)
            self.held = ask['action'] is not None and canonical(ask['action']) == canonical(ours)
            return ask
        return self.shadow.ask(decision, offer)

    def decide(self, state, me, board, **kw):
        prefix = _sha(self.table.log)
        n_log = len(self.table.log)
        reply = self.bridge.decide(state, me, board, **kw)
        i, self.index = self.index, self.index + 1
        decision = kw.get('decision') or reply.get('decision')
        ours = reply.get('action')
        rec = {'index': i, 'decision': decision, 'log_len': n_log, 'prefix_sha256': prefix, 'ours': ours,
               'turn': state.get('turnNumber'),
               'vp_max': max((p.get('victoryPoints') or 0) for p in state.get('players') or [{}])}
        if self.shadow is not None and ours is not None:
            ask = self._ask(decision, kw.get('offer'), ours)
            rec.update(crl=ask['action'], shadow_ms=ask.get('ms'))
            for key in ('error', 'placeholder_winner', 'placeholder_fallbacks', 'n_actions', 'unpaired'):
                if key in ask:
                    rec[key] = ask[key]
            rec['agree'] = None if ask['action'] is None else canonical(ask['action']) == canonical(ours)
            rec['bucket'] = bucket(decision, ours, ask['action'])
        self.records.append(rec)
        if self.override is not None and i == self.override['index']:
            self.override_applied = {'prefix_ok': prefix == self.override['prefix_sha256'],
                                     'decision_ok': decision == self.override['decision']}
            action = self.override['action']
            if canonical(action) != canonical(ours):  # branch B; branch A (our own action) keeps the reply
                reply = {'decision': reply.get('decision'), 'action': action, 'think_ms': reply.get('think_ms', 0)}
        return reply


def play(seed: int, rotation: int, opponents: list[str], candidate: str, max_actions: int, *,
         variant: str | None = None, override: dict | None = None) -> dict:
    """One game: ``variant`` set = trunk with the shadow probe; ``override`` set = a branch."""
    from .client import LocalTable, SeatDriver
    t0 = time.perf_counter()
    specs = [candidate, *opponents]
    table = LocalTable(seed, max_actions=max_actions)
    colors = table.colors
    table.client(colors[0]).enable_events()
    refused = dict.fromkeys(colors, 0)
    submit = table.submit

    def counted(color, action):
        result = submit(color, action)
        if not result['success']:
            refused[color] += 1
        return result
    table.submit = counted
    by_position = arena.seat_assignment(specs, rotation)
    seats, probe = {}, None
    for position, color in enumerate(colors):
        slot = (position - rotation) % 4
        game_id = f'arena-{seed}-r{rotation}-{color}'
        seat = arena.make_seat(by_position[position], table, color, arena.participant_seed(seed, rotation, slot),
                               game_id)
        if position == rotation:
            shadow = (Shadow(table.client(color), color, arena.participant_seed(seed, rotation, 0), variant)
                      if variant else None)
            seat.bridge = probe = Probe(seat.bridge, table, color, shadow=shadow, override=override)
        table.seats[color] = seats[color] = seat
    crash = None
    try:
        outcome = table.play()
    except Exception as exc:  # noqa: BLE001
        crash = f'{type(exc).__name__}: {exc}'[:500]
        outcome = {'winner': None, 'actions': table.actions, 'turns': table.state.turn_number,
                   'vp': {c.value: table.state.compute_vp(c) for c in table.state.turn_order}}
    if probe.held is not None:
        probe.shadow.close()
    errors, audit_failures, placeholder = 0, 0, 0
    for color in colors:
        seat = seats[color]
        if isinstance(seat, SeatDriver):
            audit = seat.audit()
            audit_failures += audit['timeouts'] != 0 or not audit['log_verified']
            errors += seat.stats.get('errors', 0)
            seat.bridge.end_game(seat.game_id)
        else:
            stats = getattr(seat, 'stats', None) or {}
            errors += int(stats.get('errors', 0))
            placeholder += 'placeholder_winner' in stats
            try:
                seat.close()
            except Exception as exc:  # noqa: BLE001
                crash = crash or f'{type(exc).__name__}: {exc}'[:500]
    me = colors[rotation]
    winner = outcome['winner']
    row = {'seed': seed, 'rotation': rotation, 'color': me, 'won': winner == me, 'winner': winner,
           'vp': outcome['vp'][me], 'vp_all': [outcome['vp'][c] for c in colors], 'turns': outcome['turns'],
           'actions': outcome['actions'], 'truncated': winner is None and crash is None,
           'rejected': sum(refused.values()), 'errors': errors, 'audit_failures': audit_failures,
           'crash': crash, 'placeholder_seats': placeholder, 'action_trace_sha256': _sha(table.log),
           'decisions_ours': probe.index}
    row['healthy'] = not (row['rejected'] or errors or audit_failures or crash)
    if variant:
        row['records'] = probe.records
    if override is not None:
        row['override_applied'] = probe.override_applied
        row['healthy'] = row['healthy'] and bool(probe.override_applied) and all(probe.override_applied.values())
    row['seconds'] = round(time.perf_counter() - t0, 3)
    return row


def answer_status(rec: dict) -> str | None:
    """How a decision record's catanrl answer counts: ``eligible`` (compared; in the rates and fork pool),
    ``unpaired`` (a declared unpaired steal), ``placeholder`` (the #410 stand-aside, with or
    without a #440 ``mandatory_move`` fallback action, which is no Greedy choice), ``error`` (a failed or
    mismatched shadow query) or ``missing`` (no answer for any other reason). None for a record never asked."""
    if 'agree' not in rec and 'crl' not in rec:
        return None
    if rec.get('error'):
        return 'error'
    if 'placeholder_winner' in rec or 'placeholder_fallbacks' in rec:
        # the worker's replay ended on a placeholder win: no answer, or a mandatory_move fallback (#440) that is
        # no Greedy choice; never compared, never forked
        return 'placeholder'
    if rec.get('crl') is None:
        return 'unpaired' if 'unpaired' in rec else 'missing'
    return 'eligible' if rec.get('agree') in (True, False) else 'missing'


def tally(records: list[dict], chosen_indices=()) -> dict:
    """Per bucket [decisions, disagreements, forks] over eligible records only (the fork pool's records)."""
    chosen = set(chosen_indices)
    out = {}
    for rec in records:
        if answer_status(rec) == 'eligible':
            row = out.setdefault(rec['bucket'], [0, 0, 0])
            row[0] += 1
            row[1] += not rec['agree']
            row[2] += rec['index'] in chosen
    return out


def select_forks(records: list[dict], seed: int, rotation: int, per_bucket: int, max_forks: int) -> list[dict]:
    """Seeded stratified draw of eligible disagreements: up to ``per_bucket`` per bucket, ``max_forks`` in all."""
    rng = random.Random(f'loss-attribution:{seed}:{rotation}')
    pools = {}
    for rec in records:
        if answer_status(rec) == 'eligible' and rec['agree'] is False:
            pools.setdefault(rec['bucket'], []).append(rec)
    for name in pools:
        rng.shuffle(pools[name])
        pools[name] = pools[name][:per_bucket]
    chosen, order = [], [b for b in BUCKETS if b in pools]
    while len(chosen) < max_forks and any(pools[b] for b in order):
        for b in order:
            if pools[b] and len(chosen) < max_forks:
                chosen.append(pools[b].pop(0))
    return sorted(chosen, key=lambda r: r['index'])


def run_trunk(task: dict) -> dict:
    """A trunk, its forks and its fidelity replays (one worker task)."""
    seed, rotation = task['seed'], task['rotation']
    common = dict(opponents=task['opponents'], candidate=task['candidate'], max_actions=task['max_actions'])
    t0 = time.perf_counter()
    trunk = play(seed, rotation, variant=task['variant'], **common)
    out = {'trunk': trunk, 'forks': [], 'fidelity': {},
           'requested': {k: bool(task.get(k)) for k in ('replay_a', 'replay_plain')}}
    if not trunk['healthy']:
        out['seconds'] = round(time.perf_counter() - t0, 3)
        return out
    chosen = select_forks(trunk['records'], seed, rotation, task['per_bucket'], task['max_forks'])
    out['tally'] = tally(trunk['records'], [c['index'] for c in chosen])
    for rec in chosen:
        override = {k: rec[k] for k in ('index', 'decision', 'prefix_sha256')}
        f0 = time.perf_counter()
        branch = play(seed, rotation, override={**override, 'action': rec['crl']}, **common)
        out['forks'].append({'index': rec['index'], 'bucket': rec['bucket'], 'decision': rec['decision'],
                             'ours': rec['ours'], 'crl': rec['crl'], 'turn': rec['turn'], 'vp_max': rec['vp_max'],
                             'a_won': trunk['won'], 'a_vp': trunk['vp'], 'b_won': branch['won'], 'b_vp': branch['vp'],
                             'b_truncated': branch['truncated'], 'b_healthy': branch['healthy'],
                             'b_crash': branch['crash'], 'b_rejected': branch['rejected'],
                             'override_applied': branch['override_applied'],
                             'seconds': round(time.perf_counter() - f0, 3)})
    if task.get('replay_a') and chosen:
        rec = chosen[0]
        override = {k: rec[k] for k in ('index', 'decision', 'prefix_sha256')}
        replay = play(seed, rotation, override={**override, 'action': rec['ours']}, **common)
        out['fidelity']['replay_a'] = {'index': rec['index'], 'healthy': replay['healthy'],
                                       'trace_equal': replay['action_trace_sha256'] == trunk['action_trace_sha256'],
                                       'seconds': replay['seconds']}
    if task.get('replay_plain'):
        replay = play(seed, rotation, **common)
        out['fidelity']['replay_plain'] = {'healthy': replay['healthy'],
                                           'trace_equal': replay['action_trace_sha256'] == trunk['action_trace_sha256'],
                                           'seconds': replay['seconds']}
    out['seconds'] = round(time.perf_counter() - t0, 3)
    return out
