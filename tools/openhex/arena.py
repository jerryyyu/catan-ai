"""OpenHex arena: seeded, paired, seat-rotated 4-player games on the pinned reference engine.

The DEV table (it replaces JSettlers). Every game runs on ``LocalTable`` with the ladder's 4p config
(``LADDER_4P``: 10 VP, discard limit 7, normal robber, random dice; 5 settlements, 4 cities, 15 roads are
the reference engine's fixed piece limits), the OpenHex engine authoritative for every move.

Seat specs are plain strings so configs stay JSON:

* ``ours:<policy_name>``: our policy (``catan_ai.bots.make_policy``) through ``SeatDriver`` + ``Bridge`` on
  ``table.client(color)``, exactly the ladder daemon's path. It sees only the server's filtered view. Any
  bridge-reply key beyond ``STANDARD_REPLY_KEYS`` (a per-decision diagnostic) is kept per seat in the game
  row's ``diagnostics``, with ``reply_fallbacks`` counting replies that carried a ``fallback``.
* ``native:random``: ``NativeRandomBot`` (uniform over reference-engine-valid moves, with trades).
* ``plugin:<module>:<factory>[:<arg>]``: ``importlib.import_module(module).<factory>(client=..., color=...,
  seed=..., arg=...)`` returns the seat. This is how other bots (lane B's ladder-bot clones) plug in.

Plugin interface. ``client`` is the ladder client interface for this seat (``tools.openhex.client.LocalClient``):
``get_state(game_id)`` (the filtered view the ladder serves: ``{"game", "state", "your_color"}``),
``get_board(game_id)``, ``submit_action(game_id, action)`` (OpenHex API action JSON; returns
``{"success", "error", "events"}``) and ``sleep(seconds)`` (lets every other seat answer standing offers once).
``game_id`` is any string. The returned object must provide ``step() -> 'over' | 'acted' | 'waiting'``: one
look at the game, submitting at most the moves it owes now (its turn, a discard, an answer to an offer).
A plugin reads nothing but its client; ``arg`` is the optional fourth spec field (a string, or None).
A plugin may expose ``stats`` (a dict); its ``errors`` count is added to the game's bridge errors.

A matchup is a candidate spec, three opponent specs and a seed block ``[first, count]``. Each seed plays the
same board, turn order and dice seed four times: rotation ``r`` seats the candidate at turn-order position
``r`` and the opponents, in their fixed cyclic order, at ``r+1``, ``r+2``, ``r+3`` (mod 4). Participant seeds
depend only on (seed, rotation, slot), so a candidate receipt and a control receipt with the same opponents
and seeds meet identical opponents. Games run in spawned worker processes with ``PYTHONHASHSEED=0``; results
depend only on the seeds, never on the worker count.

Health fails closed: any rejected action (by any seat, counted at the table's submit), bridge error, crash or
failed action-log audit marks the game unhealthy, and ``pair`` refuses a receipt with more than 1% unhealthy
games. Truncated games (no winner within ``max_actions``) count as losses for every seat and are reported.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import importlib
import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import NormalDist, mean, stdev
from typing import TYPE_CHECKING

from .fast_state_copy import TYPED_COPY

if TYPE_CHECKING:
    from .client import LocalTable

ROOT = Path(__file__).resolve().parents[2]

SCHEMA = 'openhex-arena-v1'
MAX_UNHEALTHY_FRACTION = 0.01
SD_FLOOR = 0.25          # catan_ai.inference.DEFAULT_SD_FLOOR
MIN_LCB_SEEDS = 128      # catan_ai.inference.paired_normal_lcb returns None below this
MIN_SEEDS_BELOW_FLOOR = 512
PROGRESS_SECONDS = 60
STALL_TICKS = 10         # progress lines, so 10 minutes; the longest of 61,232 recorded games took 53 s (2026-12-23)


class NativeRandomBot:
    """An OpenHex-native random player on the reference engine (not through our bridge)."""

    def __init__(self, table: LocalTable, color: str, seed: int, *, build_bias: float = 0.85,
                 offer_rate: float = 0.25, accept_rate: float = 0.35):
        self.table, self.color = table, color
        self.rng = random.Random(seed)
        self.build_bias, self.offer_rate, self.accept_rate = build_bias, offer_rate, accept_rate
        self.offered_turn = None
        oh = table.oh
        self.Action, self.PlayerColor = oh.Action, oh.PlayerColor
        self.Resource = list(oh.Resource)

    # -- helpers --------------------------------------------------------------------------------
    def _valid(self, action) -> bool:
        return self.table.engine._validate(self.table.state, action) is None

    def _submit(self, action) -> bool:
        from openhex.json_codec import _action_to_json
        d = _action_to_json(action)
        d.pop('player', None)
        return self.table.submit(self.color, d)['success']

    def _act(self, type_, **kw):
        return self.Action(type=type_, player=self.PlayerColor(self.color), **kw)

    def _vertices(self):
        seen = []
        for t in self.table.state.board.tiles:
            for v in t.location.vertices():
                if v not in seen:
                    seen.append(v)
        return seen

    def _edges(self):
        seen = []
        for t in self.table.state.board.tiles:
            for e in t.location.edges():
                if e not in seen:
                    seen.append(e)
        return seen

    def _first_valid(self, candidates):
        candidates = list(candidates)
        self.rng.shuffle(candidates)
        return next((a for a in candidates if self._valid(a)), None)

    # -- play -----------------------------------------------------------------------------------
    def step(self) -> str:
        s = self.table.state
        if s.winner is not None:
            return 'over'
        me = self.PlayerColor(self.color)
        pa = s.pending_action
        if pa is not None and pa.type == 'discardResources':
            if me not in (pa.players or {}):
                return 'waiting'
            pool = [r for r, n in s.get_player(me).hand.items() for _ in range(n)]
            self.rng.shuffle(pool)
            picked = {}
            for r in pool[:pa.players[me]]:
                picked[r] = picked.get(r, 0) + 1
            self._submit(self._act('discardResources', resources=picked))
            return 'acted'
        if s.current_player != me:
            return self._answer(s, me)
        kind = pa.type if pa is not None else None
        if kind == 'placeInitialSettlement':
            action = self._first_valid(self._act(kind, vertex=v) for v in self._vertices())
        elif kind == 'placeInitialRoad':
            last = s.last_setup_settlement
            action = self._first_valid(self._act(kind, vertices=(last, v)) for v in last.adjacent_vertices())
        elif kind == 'rollDice':
            knight = self._first_valid(self._act('playKnight', location=t.location) for t in s.board.tiles)
            action = knight if knight is not None and self.rng.random() < 0.2 else self._act('rollDice')
        elif kind == 'moveRobber':
            action = self._first_valid(self._act(kind, location=t.location) for t in s.board.tiles)
        elif kind == 'stealFromPlayer':
            action = self._act(kind, target=self.rng.choice(pa.targets))
        elif kind == 'placeFreeRoad':
            action = self._first_valid(self._act(kind, vertices=e.vertices) for e in self._edges())
        else:
            action = self._main(s, me)
        if action is None:
            action = self.table.engine.default_action(s, me)
        self._submit(action)
        return 'acted'

    def _answer(self, s, me) -> str:
        for t in s.trades:
            if t.counter_to is None and me not in t.accepting and me not in t.rejected:
                accept = self._act('acceptTrade', trade_id=t.trade_id)
                if self.rng.random() < self.accept_rate and self._valid(accept):
                    self._submit(accept)
                else:
                    self._submit(self._act('rejectTrade', trade_id=t.trade_id))
                return 'acted'
        return 'waiting'

    def _main(self, s, me):
        R = self.Resource
        builds = []
        for v in self._vertices():
            builds.append(self._act('buildCity', vertex=v))
            builds.append(self._act('buildSettlement', vertex=v))
        builds.append(self._act('buyDevCard'))
        cards = [self._act('playKnight', location=t.location) for t in s.board.tiles]
        cards += [self._act('playRoadBuilding'), self._act('playMonopoly', resource=self.rng.choice(R)),
                  self._act('playYearOfPlenty', resources=[self.rng.choice(R), self.rng.choice(R)])]
        roads = [self._act('buildRoad', vertices=e.vertices) for e in self._edges()]
        if self.rng.random() < self.build_bias:
            for group in (builds, cards, roads if self.rng.random() < 0.6 else []):
                action = self._first_valid(group)
                if action is not None:
                    return action
        hand = s.get_player(me).hand
        if self.rng.random() < 0.3:
            bank = []
            for give in R:
                rate = s.board.best_trade_rate(me, give)
                if hand.get(give, 0) >= rate:
                    bank += [self._act('tradeWithBank', offering={give: rate}, requesting={r: 1})
                             for r in R if r != give]
            action = self._first_valid(bank)
            if action is not None:
                return action
        if self.offered_turn != s.turn_number and self.rng.random() < self.offer_rate:
            self.offered_turn = s.turn_number
            held = [r for r in R if hand.get(r, 0)]
            if held:
                give = self.rng.choice(held)
                want = self.rng.choice([r for r in R if r != give])
                propose = self._act('proposeTrade', offering={give: 1}, requesting={want: 1})
                if self._valid(propose) and self._submit(propose):
                    return self._settle_offer(me)
        return self._act('endTurn')

    def _settle_offer(self, me):
        self.table.respond(self.color)
        s = self.table.state
        mine = [t for t in s.trades if t.proposer == me and t.counter_to is None]
        if mine:
            t = mine[-1]
            if t.accepting:
                confirm = self._act('confirmTrade', trade_id=t.trade_id, partner=self.rng.choice(t.accepting))
                if self._valid(confirm):
                    return confirm
            return self._act('cancelTrade', trade_id=t.trade_id)
        return self._act('endTurn')




# ---------------------------------------------------------------------------------------------
# Shared helpers (also used by scripts/openhex_local.py)
# ---------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(math.ceil(q * len(values))) - 1)]


def source_revision() -> dict:
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', 'status', '--porcelain', '--', 'src', 'tools', 'scripts'], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return {'head': head, 'dirty': bool(dirty)}


# ---------------------------------------------------------------------------------------------
# Seats
# ---------------------------------------------------------------------------------------------

PIECE_LIMITS = {'max_settlements': 5, 'max_cities': 4, 'max_roads': 15}  # the ladder's (GameConfig defaults)


def parse_seat(spec: str) -> dict:
    """``ours:<policy>`` | ``native:random`` | ``plugin:<module>:<factory>[:<arg>]`` -> its parts."""
    if not isinstance(spec, str):
        raise ValueError(f'seat spec must be a string: {spec!r}')
    kind, _, rest = spec.partition(':')
    if kind == 'ours' and rest and ':' not in rest:
        return {'kind': 'ours', 'policy': rest}
    if kind == 'native' and rest == 'random':
        return {'kind': 'native', 'bot': 'random'}
    if kind == 'plugin':
        parts = rest.split(':', 2)
        if len(parts) >= 2 and all(parts[:2]):
            return {'kind': 'plugin', 'module': parts[0], 'factory': parts[1],
                    'arg': parts[2] if len(parts) == 3 else None}
    raise ValueError(f'unknown seat spec {spec!r} (ours:<policy> | native:random | plugin:<module>:<factory>[:<arg>])')


def _diagnostic_factory(policy):
    from . import cr100k

    return cr100k.make_policy if policy == cr100k.POLICY else None


def make_seat(spec: str, table, color: str, seed: int, game_id: str):
    """The participant for ``spec`` at ``color`` of ``table``."""
    seat = parse_seat(spec)
    if seat['kind'] == 'ours':
        from .client import SeatDriver
        factory = _diagnostic_factory(seat['policy'])
        bridge = _recording_bridge()(seat['policy'], seed=seed, factory=factory)
        return SeatDriver(table.client(color), bridge, game_id)
    if seat['kind'] == 'native':
        return NativeRandomBot(table, color, seed)
    factory = getattr(importlib.import_module(seat['module']), seat['factory'])
    participant = factory(client=table.client(color), color=color, seed=seed, arg=seat['arg'])
    if not callable(getattr(participant, 'step', None)):
        raise TypeError(f'plugin {spec} returned {type(participant).__name__} without step()')
    return participant


# Bridge reply keys every decision carries (the standard fields and the translation itself). Any other key a
# bridge reply exposes (e.g. a search's ``opening`` record) is a per-decision diagnostic kept in the game row.
STANDARD_REPLY_KEYS = frozenset({'decision', 'action', 'think_ms', 'engine_legal', 'allowed', 'fallback',
                                 'engine_action', 'recipient', 'robber_action', 'partners'})


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))


def _recording_bridge():
    """``decide.Bridge`` that keeps each reply's non-standard keys and counts its fallbacks."""
    from .decide import Bridge

    class RecordingBridge(Bridge):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.diagnostics: list[dict] = []
            self.reply_fallbacks = 0

        def decide(self, *args, **kw):
            reply = super().decide(*args, **kw)
            if reply.get('fallback'):
                self.reply_fallbacks += 1
            extra = {k: v for k, v in reply.items() if k not in STANDARD_REPLY_KEYS}
            if extra:
                self.diagnostics.append(_jsonable({'decision': reply.get('decision'), **extra}))
            return reply
    return RecordingBridge


def seat_assignment(specs: list[str], rotation: int) -> list[str]:
    """Specs by turn-order position: the candidate (``specs[0]``) at ``rotation``, opponents cyclic after it."""
    if len(specs) != 4 or rotation not in range(4):
        raise ValueError('four seat specs and a rotation in 0..3 required')
    return [specs[(position - rotation) % 4] for position in range(4)]


def participant_seed(seed: int, rotation: int, slot: int) -> int:
    return ((seed * 4 + rotation) * 4 + slot) % (2 ** 31)


# ---------------------------------------------------------------------------------------------
# One game
# ---------------------------------------------------------------------------------------------

def play_game(seed: int, rotation: int, specs: list[str], max_actions: int = 5000, *,
              capture_replay=None) -> tuple[dict, list[float]]:
    """Play one arena game; returns (per-game row, our seats' think times in ms)."""
    from .client import LocalTable, SeatDriver
    t0 = time.perf_counter()
    table = LocalTable(seed, max_actions=max_actions)
    limits = {k: getattr(table.state.config, k) for k in PIECE_LIMITS}
    if limits != PIECE_LIMITS:
        raise RuntimeError(f'reference engine piece limits {limits} differ from the ladder {PIECE_LIMITS}')
    colors = table.colors
    refused = dict.fromkeys(colors, 0)
    submit = table.submit

    def counted(color, action):  # every seat's writes, parse failures included (they never reach table.log)
        result = submit(color, action)
        if not result['success']:
            refused[color] += 1
        return result
    table.submit = counted
    by_position = seat_assignment(specs, rotation)
    seats = {}
    for position, color in enumerate(colors):
        slot = (position - rotation) % 4
        game_id = f'arena-{seed}-r{rotation}-{color}'
        table.seats[color] = seats[color] = make_seat(by_position[position], table, color,
                                                      participant_seed(seed, rotation, slot), game_id)
    crash = None
    try:
        outcome = table.play()
    except Exception as exc:  # noqa: BLE001 (a crash is an unhealthy game, recorded, never a silent loss)
        crash = f'{type(exc).__name__}: {exc}'
        outcome = {'winner': None, 'actions': table.actions, 'turns': table.state.turn_number,
                   'vp': {c.value: table.state.compute_vp(c) for c in table.state.turn_order}}
    rejected = [refused[c] for c in colors]
    errors = [0] * 4
    fallbacks = [0] * 4
    defaults = [0] * 4
    audit_failures = 0
    diagnostics: list[list[dict]] = [[] for _ in range(4)]
    plugin_diagnostics = {}
    reply_fallbacks = [0] * 4
    think: list[float] = []
    for position, color in enumerate(colors):
        seat = seats[color]
        if isinstance(seat, SeatDriver):
            audit = seat.audit()
            if audit['timeouts'] != 0 or not audit['log_verified']:
                audit_failures += 1
            errors[position] = seat.stats.get('errors', 0)
            fallbacks[position] = seat.stats['fallbacks']
            defaults[position] = seat.stats['defaults']
            think += seat.stats['think_ms']
            diagnostics[position] = seat.bridge.diagnostics
            reply_fallbacks[position] = seat.bridge.reply_fallbacks
            seat.bridge.end_game(seat.game_id)
        else:
            errors[position] = int((getattr(seat, 'stats', None) or {}).get('errors', 0))
            details = getattr(seat, 'arena_diagnostics', None)
            if callable(details):
                plugin_diagnostics[str(position)] = details()
            close = getattr(seat, 'close', None)
            if callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 (capture failures without losing the game outcome)
                    crash = crash or f'{type(exc).__name__}: {exc}'
    winner = outcome['winner']
    winner_position = colors.index(winner) if winner else None
    row = {
        'seed': seed, 'rotation': rotation, 'candidate_position': rotation, 'turn_order': colors,
        'seats': by_position, 'winner_position': winner_position,
        'winner_spec': by_position[winner_position] if winner_position is not None else None,
        'candidate_won': winner_position == rotation,
        'vp': [outcome['vp'][c] for c in colors], 'turns': outcome['turns'], 'actions': outcome['actions'],
        'truncated': winner is None and crash is None, 'rejected': rejected, 'bridge_errors': errors,
        'fallbacks': fallbacks, 'defaults': defaults, 'audit_failures': audit_failures, 'crash': crash,
        'decisions_ours': len(think), 'reply_fallbacks': reply_fallbacks, 'diagnostics': diagnostics,
    }
    row['healthy'] = not (sum(rejected) or sum(errors) or audit_failures or crash)
    if plugin_diagnostics:
        row['plugin_diagnostics'] = plugin_diagnostics
    if table._events is not None:
        events = table.client(colors[rotation]).get_events(-1)
        color = colors[rotation]
        row['action_trace_sha256'] = hashlib.sha256(
            json.dumps(table.log, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()
        row['candidate_builds_and_trades'] = {
            'settlements': sum(e['event']['type'] == 'settlementBuilt' and e['event'].get('player') == color for e in events),
            'completed_trades': sum(e['event']['type'] == 'tradeExecuted'
                                    and color in (e['event'].get('player'), e['event'].get('partner')) for e in events),
        }
    if capture_replay is not None and row['healthy'] and winner is not None:
        capture_replay(table)
    row['seconds'] = round(time.perf_counter() - t0, 3)
    return row, think


def _task(args):
    seed, rotation, specs, max_actions = args
    return play_game(seed, rotation, specs, max_actions)


TIMING_KEYS = ('seconds',)


# ---------------------------------------------------------------------------------------------
# Matchups and receipts
# ---------------------------------------------------------------------------------------------

def load_config(path: Path) -> tuple[dict, str]:
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    validate_config(config)
    return config, hashlib.sha256(raw).hexdigest()


def validate_config(config: dict) -> None:
    from .client import LADDER_4P
    if config.get('kind') != 'openhex-arena':
        raise ValueError('config kind must be "openhex-arena"')
    seeds = config.get('seeds')
    if not (isinstance(seeds, list) and len(seeds) == 2 and all(isinstance(x, int) and x >= 0 for x in seeds)
            and seeds[1] >= 1):
        raise ValueError('seeds must be [first, count] with count >= 1')
    if config.get('ladder_config', LADDER_4P) != LADDER_4P:
        raise ValueError(f'ladder_config must be the ladder 4p config {LADDER_4P}')
    names = set()
    for m in config.get('matchups') or []:
        if m.get('name') in names or not m.get('name'):
            raise ValueError('every matchup needs a unique name')
        names.add(m['name'])
        if len(m.get('opponents') or []) != 3:
            raise ValueError(f'matchup {m["name"]}: three opponents required')
        for spec in [m['candidate'], *m['opponents']]:
            parse_seat(spec)
    if not names:
        raise ValueError('at least one matchup required')
    if 'gates' in config and config.get('role') != DEV_ROLE:
        raise ValueError(f'a config with gates must declare role {DEV_ROLE!r}')
    for gate in config.get('gates') or []:
        for key in ('candidate', 'control'):
            if gate.get(key) not in names:
                raise ValueError(f'gate {gate.get("field")}: {key} {gate.get(key)!r} is not a matchup')
        if gate.get('candidate') == gate.get('control'):
            raise ValueError(f'gate {gate.get("field")}: candidate and control are the same matchup')
    analysis = config.get('analysis', {})
    floor = analysis.get('variance_floor', SD_FLOOR)
    if not 0 <= floor <= 1 or not 0 < analysis.get('alpha', .05) < 1:
        raise ValueError('analysis.variance_floor in [0, 1] and alpha in (0, 1) required')


def shard_seeds(seeds: list[int], shard: tuple[int, int] = (0, 1)) -> list[int]:
    k, n = shard
    if not 0 <= k < n:
        raise ValueError('shard must be K/N with 0 <= K < N')
    first, count = seeds
    return [s for i, s in enumerate(range(first, first + count)) if i % n == k]


def resolve_workers(value):
    """Resolve an explicit worker count or one worker per CPU available to this process."""
    available_cpus = getattr(os, 'process_cpu_count', os.cpu_count)
    workers = (available_cpus() or 1) if value == 'all' else int(value)
    if workers < 1:
        raise ValueError('workers must be a positive integer or all')
    return workers


class ArenaStalled(RuntimeError):
    pass


def _watch(futures: list, tasks: list[tuple], workers: int, name: str) -> None:
    """Return when every game is finished or one has failed. Prints how many games are finished, never a result.

    Raises ``ArenaStalled`` when one game has been running for ``STALL_TICKS`` progress lines. Counting lines and not
    the clock keeps a paused or sleeping run from looking stalled.
    """
    finished, over, lock, ticks = [0], threading.Event(), threading.Lock(), {}

    def count(future):
        with lock:   # early games are counted in this thread, later ones in the pool's
            finished[0] += 1
            if finished[0] == len(futures) or future.exception():
                over.set()
    for future in futures:
        future.add_done_callback(count)
    while futures and not over.wait(PROGRESS_SECONDS):
        # Games start in order. The pool also calls one queued game "running": it is the last, so it is cut off.
        running = [i for i, future in enumerate(futures) if future.running()][:workers]
        ticks = {i: ticks.get(i, 0) + 1 for i in running}
        print(f'arena {name}: {finished[0]} of {len(futures)} games finished', file=sys.stderr, flush=True)
        stuck = [i for i in running if ticks[i] >= STALL_TICKS]
        if stuck:
            raise ArenaStalled(f'ARENA STALLED {name}: {len(stuck)} of {len(running)} running games did not finish in '
                               f'{STALL_TICKS * PROGRESS_SECONDS / 60:g} minutes; seed/rotation '
                               + ', '.join('{}/{}'.format(*tasks[i][:2]) for i in stuck))


def run_games(tasks: list[tuple], workers: int, name: str = 'games') -> list[tuple[dict, list[float]]]:
    """Play ``tasks`` in ``workers`` spawned processes (``PYTHONHASHSEED=0``); results in task order.

    A failed or stalled run stops its own workers at once, since a stuck game would never let the pool close.
    """
    if workers < 1:
        raise ValueError('workers must be >= 1')
    previous = os.environ.get('PYTHONHASHSEED')
    os.environ['PYTHONHASHSEED'] = '0'  # read by each spawned interpreter at start-up
    try:
        from scripts._worker_env import single_thread_blas
        context = multiprocessing.get_context('spawn')
        with single_thread_blas(workers), \
                concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            others = set(multiprocessing.active_children())
            try:
                futures = [pool.submit(_task, task) for task in tasks]
                _watch(futures, tasks, workers, name)
                for future in futures:   # a failed game raises here, before an unfinished one is waited for
                    if future.done():
                        future.result()
                return [future.result() for future in futures]
            except BaseException:
                for worker in set(multiprocessing.active_children()) - others:
                    worker.kill()   # the pool sees it, fails what is left and closes
                raise
    finally:
        if previous is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = previous


def run_matchup(config: dict, config_sha256: str, matchup: dict, *, workers: int = 1,
                shard: tuple[int, int] = (0, 1), log=None, admission: dict | None = None) -> dict:
    """Play one matchup over the config's seed block (or one shard of it) and return its receipt."""
    if config.get('role') == DEV_ROLE and admission is None:
        raise AdmissionRefused('a DEV config runs only after admit() (scripts/openhex_arena.py)')
    from scripts.openhex_build import verify
    from .client import LADDER_4P
    pinned = verify()
    specs = [matchup['candidate'], *matchup['opponents']]
    from . import catanrl
    external_specs = sorted({spec for spec in specs if spec == catanrl.SEAT_SPEC
                             or spec.startswith(catanrl.SEAT_SPEC + ':')})
    external = {spec: catanrl.probe(parse_seat(spec)['arg']) for spec in external_specs}
    if config.get('role') == DEV_ROLE and 'qualification' in config:
        expected = {k: v['qualified_external'] for k, v in admission['policies'].items()
                    if 'qualified_external' in v}
        if not expected or external != expected:
            raise AdmissionRefused('runtime differs from qualified field')
    max_actions = int(config.get('max_actions', 5000))
    seeds = shard_seeds(config['seeds'], shard)
    tasks = [(s, r, specs, max_actions) for s in seeds for r in range(4)]
    started = time.time()
    results = run_games(tasks, workers, matchup['name'])
    elapsed = time.time() - started
    rows = [row for row, _ in results]
    think = [t for _, ts in results for t in ts]
    if log:
        for row in rows:
            log(json.dumps({k: row[k] for k in ('seed', 'rotation', 'winner_spec', 'turns', 'healthy', 'seconds')}))
    try:
        from catan_ai.engine import BACKEND as backend
    except Exception:  # noqa: BLE001
        backend = None
    receipt = {
        'kind': 'openhex-arena', 'schema': SCHEMA, 'config': config, 'config_sha256': config_sha256,
        'matchup': {'name': matchup['name'], 'candidate': matchup['candidate'], 'opponents': matchup['opponents']},
        'seeds': config['seeds'], 'shard': list(shard), 'seat_rotation':
            'rotation r: candidate at turn-order position r, opponents in listed order at r+1, r+2, r+3 (mod 4)',
        'ladder_config': {**LADDER_4P, **PIECE_LIMITS}, 'max_actions': max_actions,
        'source': source_revision(), 'openhex': pinned, 'engine_backend': backend,
        'state_copy': TYPED_COPY,   # LocalTable's typed OpenHex state copy (exact; fast_state_copy)
        'python_hash_seed': '0', 'workers': workers,
        'elapsed_s': round(elapsed, 2), 'games_per_minute': round(60 * len(rows) / elapsed, 2) if elapsed else None,
        'think_ms_ours': {'n': len(think), 'p50': percentile(think, .5), 'p95': percentile(think, .95),
                          'max': max(think) if think else None},
        'per_game': rows,
    }
    receipt.update(summarize(rows))
    if external:
        stock_root = ROOT / 'runs/external/catanrl'
        if any(catanrl.identity(stock_root, parse_seat(spec)['arg']) != pin for spec, pin in external.items()):
            raise AdmissionRefused('catanrl identity changed during the matchup')
        # Preserve the released stock comparator's receipt shape.
        receipt['catanrl'] = external[catanrl.SEAT_SPEC] if list(external) == [catanrl.SEAT_SPEC] else external
        receipt['external_poll_ms'] = external_poll_summary(rows)
    if config.get('role') == DEV_ROLE:
        if check_artifacts(config) != admission['artifacts']:
            raise AdmissionRefused('a pinned artifact changed while the matchup ran; the receipt is not written')
        receipt['admission'] = admission
    return receipt


def external_poll_summary(rows: list[dict]) -> dict:
    polls = [p for row in rows for p in row.get('plugin_diagnostics', {}).values()]
    summary = {}
    for key in ('poll_ms', 'upstream_ms'):
        values = [ms for poll in polls for ms in poll[key]]
        summary[key] = {'n': len(values), 'p50': percentile(values, .5), 'p95': percentile(values, .95)}
    return summary


def summarize(rows: list[dict]) -> dict:
    """Totals, health and the candidate's raw win share (Wilson 95%) over ``rows``."""
    games = len(rows)
    unhealthy = sum(1 for r in rows if not r['healthy'])
    wins = sum(1 for r in rows if r['candidate_won'])
    wins_by_position = [sum(1 for r in rows if r['candidate_won'] and r['rotation'] == p) for p in range(4)]
    opponents_won = {}
    for r in rows:
        if r['winner_position'] is not None and not r['candidate_won']:
            slot = (r['winner_position'] - r['rotation']) % 4
            opponents_won[slot] = opponents_won.get(slot, 0) + 1
    return {
        'games': games, 'truncated': sum(1 for r in rows if r['truncated']),
        'crashes': sum(1 for r in rows if r['crash']), 'unhealthy': unhealthy,
        'unhealthy_fraction': round(unhealthy / games, 6) if games else None,
        'healthy': games > 0 and unhealthy / games <= MAX_UNHEALTHY_FRACTION,
        'rejected_actions': sum(sum(r['rejected']) for r in rows),
        'bridge_errors': sum(sum(r['bridge_errors']) for r in rows),
        'fallbacks': sum(sum(r['fallbacks']) for r in rows), 'defaults': sum(sum(r['defaults']) for r in rows),
        'candidate': {'wins': wins, 'games': games, 'win_share': round(wins / games, 4) if games else None,
                      'wilson95': wilson(wins, games), 'wins_by_position': wins_by_position},
        'opponent_wins_by_slot': [opponents_won.get(k, 0) for k in (1, 2, 3)],
        'mean_turns': round(mean(r['turns'] for r in rows), 2) if rows else None,
    }


class PairingRefused(ValueError):
    pass


# Producer identity two receipts must share to be merged or paired (Codex HOLD on #101).
IDENTITY_KEYS = ('source', 'engine_backend', 'openhex', 'seeds', 'ladder_config', 'max_actions', 'catanrl')


def row_healthy(row: dict) -> bool:
    """A game's health recomputed from its raw fields (the stored ``healthy`` flag is never trusted)."""
    return not (sum(row.get('rejected') or []) or sum(row.get('bridge_errors') or []) or row.get('audit_failures')
                or row.get('crash')) and row.get('healthy') is not False


def verify_inventory(receipt: dict, name: str = 'receipt') -> list[dict]:
    """The receipt's rows, refused unless they are exactly its declared seeds (or shard of them) x 4 rotations.

    Refuses duplicate (seed, rotation) rows, missing or extra games, a seed block that differs from the
    config's, and summary totals that disagree with the rows. Returns the rows sorted by (seed, rotation)."""
    if receipt.get('kind') != 'openhex-arena':
        raise PairingRefused(f'{name} is not an openhex-arena receipt')
    seeds = receipt.get('seeds')
    if seeds != (receipt.get('config') or {}).get('seeds'):
        raise PairingRefused(f'{name}: seed block {seeds} differs from its config')
    try:
        expected = {(s, r) for s in shard_seeds(seeds, tuple(receipt.get('shard', (0, 1)))) for r in range(4)}
    except (TypeError, ValueError) as exc:
        raise PairingRefused(f'{name}: bad seed block or shard: {exc}') from exc
    rows = receipt['per_game']
    keys = [(row['seed'], row['rotation']) for row in rows]
    if len(set(keys)) != len(keys):
        dupes = sorted({k for k in keys if keys.count(k) > 1})[:5]
        raise PairingRefused(f'{name}: duplicate (seed, rotation) rows {dupes}')
    if set(keys) != expected:
        missing, extra = sorted(expected - set(keys)), sorted(set(keys) - expected)
        raise PairingRefused(f'{name}: rows do not cover the declared seeds x 4 rotations '
                             f'({len(missing)} missing, e.g. {missing[:3]}; {len(extra)} extra, e.g. {extra[:3]})')
    rows = sorted(rows, key=lambda x: (x['seed'], x['rotation']))
    recomputed = summarize([{**row, 'healthy': row_healthy(row)} for row in rows])
    for key in ('games', 'unhealthy', 'truncated', 'candidate'):
        if key in receipt and receipt[key] != recomputed[key]:
            raise PairingRefused(f'{name}: summary {key} {receipt[key]} disagrees with its rows {recomputed[key]}')
    return rows


def _same_identity(receipts: list[tuple[str, dict]], keys=IDENTITY_KEYS) -> None:
    (base_name, base), others = receipts[0], receipts[1:]
    for name, r in others:
        for key in keys:
            if r.get(key) != base.get(key):
                raise PairingRefused(f'{name} and {base_name} differ in {key}: {r.get(key)} != {base.get(key)}')


def merge(receipts: list[dict]) -> dict:
    """Combine shard receipts of one matchup and config into one receipt (each shard verified first)."""
    if not receipts:
        raise PairingRefused('nothing to merge')
    named = [(f'shard {r.get("shard")}', r) for r in receipts]
    for name, r in named:
        verify_inventory(r, name)
    _same_identity(named, IDENTITY_KEYS + ('config_sha256', 'matchup', 'admission'))
    shards = sorted(tuple(r['shard']) for r in receipts)
    n = shards[0][1]
    if shards != [(k, n) for k in range(n)]:
        raise PairingRefused(f'shards {shards} are not a complete set of {n}')
    base = receipts[0]
    rows = sorted((row for r in receipts for row in r['per_game']), key=lambda x: (x['seed'], x['rotation']))
    rows = [{**row, 'healthy': row_healthy(row)} for row in rows]
    out = {k: v for k, v in base.items() if k not in ('per_game',)}
    elapsed = sum(r['elapsed_s'] for r in receipts)
    out.update({'shard': [0, 1], 'merged_from': [list(s) for s in shards], 'workers': None,
                'elapsed_s': round(elapsed, 2),
                'games_per_minute': round(60 * len(rows) / elapsed, 2) if elapsed else None,
                'think_ms_ours': {'per_shard': [r['think_ms_ours'] for r in receipts]}, 'per_game': rows})
    out.update(summarize(rows))
    if out.get('catanrl'):
        out['external_poll_ms'] = external_poll_summary(rows)
    verify_inventory(out, 'merged receipt')
    return out


# ---------------------------------------------------------------------------------------------
# Paired analysis
# ---------------------------------------------------------------------------------------------

def seed_shares(rows: list[dict]) -> dict[int, float]:
    """Per-seed candidate win share over the four rotations (a truncated game counts 0); verified rows only."""
    by_seed: dict[int, list[int]] = {}
    for row in rows:
        by_seed.setdefault(row['seed'], []).append(int(row['candidate_won']))
    return {seed: sum(v) / 4 for seed, v in sorted(by_seed.items())}


def pair(candidate: dict, control: dict) -> dict:
    """Seed-clustered paired comparison of two full receipts with identical opponents, seeds and producer.

    Each receipt must hold exactly its declared seeds x 4 rotations (no duplicates), at most 1% unhealthy games
    recomputed from the raw rows, and the same Catan source revision and dirty flag, engine backend, OpenHex
    commit, seed block, ladder config and analysis settings as the other. ``gate_eligible`` additionally needs
    at least 128 seeds and a clean source tree."""
    rows = {}
    for name, r in (('candidate', candidate), ('control', control)):
        if list(r.get('shard', [0, 1])) != [0, 1]:
            raise PairingRefused(f'{name} is a shard {r.get("shard")}; merge the shards first')
        rows[name] = verify_inventory(r, name)
        unhealthy = sum(1 for row in rows[name] if not row_healthy(row))
        if unhealthy > MAX_UNHEALTHY_FRACTION * len(rows[name]):
            raise PairingRefused(f'{name} receipt has {unhealthy}/{len(rows[name])} unhealthy games '
                                 f'(> {MAX_UNHEALTHY_FRACTION:.0%}); refusing to pair')
    if candidate['matchup']['opponents'] != control['matchup']['opponents']:
        raise PairingRefused('opponents differ')
    _same_identity([('candidate', candidate), ('control', control)])
    analysis = candidate['config'].get('analysis', {})
    if analysis != control['config'].get('analysis', {}):
        raise PairingRefused('analysis settings differ')
    a, b = seed_shares(rows['candidate']), seed_shares(rows['control'])
    if sorted(a) != sorted(b):
        raise PairingRefused('seed sets differ')
    alpha = analysis.get('alpha', .05)
    floor = analysis.get('variance_floor', SD_FLOOR)
    diffs = [a[s] - b[s] for s in sorted(a)]
    n = len(diffs)
    if floor < SD_FLOOR and n < MIN_SEEDS_BELOW_FLOOR:
        raise PairingRefused(f'variance_floor {floor} below {SD_FLOOR} needs at least {MIN_SEEDS_BELOW_FLOOR} seeds')
    point = mean(diffs)
    sd = stdev(diffs) if n > 1 else 0.0
    se = max(floor, sd) / math.sqrt(n)
    lcb = max(-1.0, point - NormalDist().inv_cdf(1 - alpha) * se)

    def raw(name, r):
        s = summarize([{**row, 'healthy': row_healthy(row)} for row in rows[name]])
        wins = s['candidate']['wins']
        return {'spec': r['matchup']['candidate'], 'wins': wins, 'games': s['games'],
                'win_share': s['candidate']['win_share'], 'wilson95': wilson(wins, s['games']),
                'seed_mean': round(mean(seed_shares(rows[name]).values()), 4), 'truncated': s['truncated'],
                'unhealthy': s['unhealthy'], 'config_sha256': r['config_sha256'], 'source': r['source']}
    dev = DEV_ROLE in (candidate['config'].get('role'), control['config'].get('role'))
    if dev:
        for name, r in (('candidate', candidate), ('control', control)):
            check_declared(r, label=name)
        if candidate['matchup']['name'] == control['matchup']['name']:
            raise PairingRefused('candidate and control are the same declared matchup')
        seals = [r.get('admission') for r in (candidate, control)]
        if any(seal is None for seal in seals):
            raise PairingRefused('a DEV receipt without its sealed admission record')
        for name, r in (('candidate', candidate), ('control', control)):
            try:
                check_selected_arm_seal(r['config'], r['admission'], PairingRefused)
            except PairingRefused as exc:
                raise PairingRefused(f'{name}: {exc}') from exc
        if seals[0] != seals[1]:
            differ = sorted(k for k in set(seals[0]) | set(seals[1]) if seals[0].get(k) != seals[1].get(k))
            raise PairingRefused(f'candidate and control sealed different admissions (differ in {differ}); a DEV '
                                 'declaration is paired only within one admission (artifacts, economic binding, '
                                 'per-seat checkpoints, power)')
    clean = not candidate['source'].get('dirty', True) and not control['source'].get('dirty', True)
    eligible = n >= MIN_LCB_SEEDS and clean
    return {
        'kind': 'openhex-arena-pair', 'opponents': candidate['matchup']['opponents'], 'seeds': n,
        'candidate': raw('candidate', candidate), 'control': raw('control', control),
        'identity': {k: candidate.get(k) for k in IDENTITY_KEYS},
        'paired': {'point': round(point, 5), 'sd': round(sd, 5), 'se_floored': round(se, 5),
                   'variance_floor': floor, 'alpha': alpha, 'inference': 'paired_normal',
                   'lcb': round(lcb, 5),
                   'gate_eligible': eligible,
                   'note': None if eligible else
                   f'{n} seeds < {MIN_LCB_SEEDS}: descriptive only (catan_ai.inference.paired_normal_lcb)'
                   if clean else 'a dirty source tree: descriptive only'},
    }


# ---------------------------------------------------------------------------------------------
# DEV declarations: admission (pinned artifacts, policy identities, power) and the joint verdict
# ---------------------------------------------------------------------------------------------
#
# A config with ``role: "dev"`` is a predeclared screen. Besides the arena fields it declares:
#
# * ``artifacts``: {name: {stem, npz_sha256, meta_sha256}} (stems relative to the repo root). Every plugin seat
#   must name one of these stems as its argument, except the pinned catanrl seat (``CATANRL_SEAT``), whose
#   argument is a ``catanrl.VARIANTS`` name and whose release identity (``catanrl.probe``) is sealed instead.
# * ``gates``: [{field, candidate, control, min_lcb, min_point (or null), max_p95_ms, max_rejected,
#   alternative, planning_sigma}] (matchup names); every gate must pass for a PASS.
# * ``reported``: [{field, candidate, control}] pairs reported descriptively, never gated.
# * ``power``: {power}: the joint probability, over the gates, of passing at each gate's ``alternative``.
# * ``multiplicity`` (optional, default 1): sibling screens sharing the .05 family alpha (Bonferroni); then
#   ``analysis.alpha`` must be .05 / multiplicity, which the LCB of ``pair`` applies and ``check_power`` plans at.
# * ``selected_arm`` + ``arm_pins`` (optional): a candidate whose arm a predeclared rule picks later; admission
#   refuses while ``selected_arm`` is null or not an ``arm_pins`` key (``bind_selected_arm``).
#
# ``admit`` runs before any game. It pins the served economic (fitted) checkpoint: an explicit
# ``CATAN_PARAMETER_MODEL`` other than the served binding is refused, the variable is cleared and the served one
# selected, and every seat's loaded ``model_hash`` must equal it. It refuses unless every artifact matches its
# pins, every policy seat loads (a policy may expose ``admission_identity()``; it raises when a declared component
# is missing) and the seed count reaches the declared power. It sets ``STRICT_ENV`` so spawned workers fail closed
# too. The record (artifacts, economic binding, per-seat model/value/clone hashes, power; a P1 seat also seals its
# placement net as ``setup_npz_sha256``) is sealed into each receipt, re-checked after the games, and must be
# identical across every receipt paired or judged together.

DEV_ROLE = 'dev'
CATANRL_SEAT = ('tools.openhex.catanrl', 'make')   # plugin seat admitted by its own release pins, not an artifact
STRICT_ENV = 'CATAN_ARENA_STRICT'
SELECTED_ARM_ENV = 'CATAN_ARENA_SELECTED_ARM'   # catan_ai.openhex_p1et_t12.ARM_ENV


class AdmissionRefused(ValueError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_artifacts(config: dict) -> dict:
    """{name: {stem, npz_sha256, meta_sha256}} as found on disk; refuses a missing or unpinned file."""
    out = {}
    for name, pin in sorted((config.get('artifacts') or {}).items()):
        stem = ROOT / pin['stem']
        npz, meta = Path(f'{stem}.npz'), Path(f'{stem}.meta.json')
        if not (npz.exists() and meta.exists()):
            raise AdmissionRefused(f'artifact {name}: {pin["stem"]}.npz or .meta.json is missing')
        got = {'stem': pin['stem'], 'npz_sha256': _sha256(npz), 'meta_sha256': _sha256(meta)}
        if got['npz_sha256'] != pin['npz_sha256'] or got['meta_sha256'] != pin['meta_sha256']:
            raise AdmissionRefused(f'artifact {name}: sha256 {got} differs from the declared pins')
        if json.loads(meta.read_text()).get('npz_sha256') != pin['npz_sha256']:
            raise AdmissionRefused(f'artifact {name}: its metadata names other weights')
        out[name] = got
    return out


def check_power(config: dict) -> dict:
    """Joint pass probability of the declared gates at the declared alternatives; refuses below ``power.power``."""
    from catan_ai.power import family_multiplicity, family_pass_probability
    gates, block = config.get('gates') or [], config.get('power') or {}
    target = block.get('power')
    if not gates or not isinstance(target, (int, float)):
        raise AdmissionRefused('a DEV config needs gates and power.power')
    analysis = config.get('analysis', {})
    try:
        multiplicity = family_multiplicity(config)
    except ValueError as exc:
        raise AdmissionRefused(str(exc)) from exc
    if analysis.get('alpha', .05) != .05 / multiplicity:   # Bonferroni over ``multiplicity`` sibling screens
        raise AdmissionRefused(f'DEV power is planned at one-sided alpha .05/{multiplicity} (catan_ai.power; '
                               'analysis.alpha must equal .05 / multiplicity)')
    floor = analysis.get('variance_floor', SD_FLOOR)
    seeds = config['seeds'][1]
    if seeds < MIN_LCB_SEEDS:
        raise AdmissionRefused(f'{seeds} seeds < {MIN_LCB_SEEDS}: no gate can be eligible')
    per_gate, joint = {}, 1.0
    for g in gates:
        rule = {'minimum_paired_win_lift': -1.0 if g.get('min_point') is None else g['min_point'],
                'minimum_paired_lcb': g['min_lcb']}
        prob, _, threshold = family_pass_probability(g['alternative'], g['planning_sigma'], seeds, rule,
                                                     'paired_normal', 1, floor, multiplicity)
        per_gate[g['field']] = {'pass_probability': round(prob, 4), 'point_threshold': round(threshold, 5)}
        joint *= prob
    if joint < target:
        raise AdmissionRefused(f'underpowered: {seeds} seeds pass every gate with probability {joint:.3f} '
                               f'< the declared {target}')
    return {'seeds': seeds, 'target': target, 'joint': round(joint, 4), 'gates': per_gate}


ECONOMIC_ENV = 'CATAN_PARAMETER_MODEL'


def served_economic_binding() -> dict:
    """The fitted (economic) checkpoint this snapshot serves on the running engine, with its sha256.

    Python engine: the committed checkpoint ``checkpoints/planner_parameter.json``, validated by ``load_parameters``
    (it is bound to the Python engine's source). Cython engine: the committed checkpoint is only hashed (it cannot
    load against the Cython source identity); the served one is the local copy ``scripts/bind_cython_checkpoint.py``
    wrote, which must load under ``load_parameters`` here, carry exactly the committed weight vector, and be the
    copy its bind receipt names, against the committed checkpoint's current hash, with identical weights."""
    from catan_ai.engine import BACKEND
    from catan_ai.local_checkpoint import CYTHON_PARAMETER_CHECKPOINT
    from catan_ai.parameter_planner import SERVED_CHECKPOINT, load_parameters
    if BACKEND != 'cython':
        try:
            _, served, _ = load_parameters(SERVED_CHECKPOINT)
        except (OSError, ValueError) as exc:
            raise AdmissionRefused(f'served economic checkpoint does not load: {exc}') from exc
        return {'backend': BACKEND, 'checkpoint': 'checkpoints/planner_parameter.json', 'model_hash': served}
    committed_raw = Path(SERVED_CHECKPOINT).read_bytes()
    served = hashlib.sha256(committed_raw).hexdigest()
    committed_weights = json.loads(committed_raw)['weights']
    path = Path(CYTHON_PARAMETER_CHECKPOINT)
    receipt_path = path.with_suffix('.receipt.json')
    if not (path.exists() and receipt_path.exists()):
        raise AdmissionRefused('no Cython-bound economic checkpoint (launch through scripts/cython_run.py)')
    try:
        local_weights, local, _ = load_parameters(path)
    except (OSError, ValueError) as exc:
        raise AdmissionRefused(f'the Cython-bound economic checkpoint does not load on this engine: {exc}') from exc
    if list(local_weights) != list(committed_weights):
        raise AdmissionRefused('the Cython-bound economic checkpoint carries other weights than the committed one')
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('python_checkpoint_sha256') != served or receipt.get('checkpoint_sha256') != local
            or receipt.get('weights_identical') is not True
            or Path(receipt.get('checkpoint', '')).resolve() != path.resolve()):
        raise AdmissionRefused('the Cython-bound economic checkpoint is not parity-bound to the served one '
                               '(rebind through scripts/cython_run.py)')
    return {'backend': 'cython', 'checkpoint': 'checkpoints/planner_parameter.cython.json', 'model_hash': local,
            'python_checkpoint_sha256': served, 'compatibility_trace_sha256': receipt.get('compatibility_trace_sha256')}


def _pin_economic_binding() -> dict:
    """Refuse any explicit economic-checkpoint override other than the served binding, then select the served one."""
    binding = served_economic_binding()
    override = os.environ.get(ECONOMIC_ENV)
    if override:
        try:
            got = _sha256(Path(override))
        except OSError as exc:
            raise AdmissionRefused(f'{ECONOMIC_ENV}={override} is unreadable') from exc
        if got != binding['model_hash']:
            raise AdmissionRefused(f'{ECONOMIC_ENV}={override} (sha256 {got[:12]}) is not the served economic binding '
                                   f'{binding["model_hash"][:12]}; a DEV screen plays only the served checkpoint')
    os.environ.pop(ECONOMIC_ENV, None)          # cleared; make_policy selects the served binding again
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    select_parameter_checkpoint()
    return binding


def bind_selected_arm(config: dict) -> str | None:
    """A declaration with ``selected_arm`` (a candidate whose arm is chosen by a predeclared rule after other screens)
    is admitted only once that field names one of its ``arm_pins``; the arm is exported as ``SELECTED_ARM_ENV`` for
    the seats and spawned workers. Without the field the variable is cleared."""
    os.environ.pop(SELECTED_ARM_ENV, None)
    if 'selected_arm' not in config:
        return None
    arm, options = config['selected_arm'], sorted(config.get('arm_pins') or {})
    if arm is None:
        raise AdmissionRefused('selected_arm is null: the arm is chosen by the declared rule in a launch commit '
                               'before any game')
    if not isinstance(arm, str) or arm not in options:
        raise AdmissionRefused(f'selected_arm {arm!r} is not one of the declared arm_pins {options}')
    os.environ[SELECTED_ARM_ENV] = arm
    return arm


def check_selected_arm_seal(config: dict, record: dict, refused=None) -> None:
    """Refuse an admission record whose selected-arm seats did not load the submitted config's pin.

    For a config with ``selected_arm``: the record names that arm, at least one seat loaded it, and every such seat
    sealed ``dev_arm``, ``dev_npz_sha256``, ``dev_pt_sha256`` and ``value_npz_sha256`` equal to the config's
    ``arm_pins[selected_arm]``. Without ``selected_arm`` no seat may carry a selected arm. Run by ``admit`` before
    any game and by ``pair`` (so ``verdict``) on every DEV receipt (Codex HOLD on #120 @6514a66)."""
    refused = refused or AdmissionRefused
    policies = (record or {}).get('policies') or {}
    dev = {spec: p for spec, p in policies.items() if isinstance(p, dict) and 'dev_arm' in p}
    if 'selected_arm' not in config:
        if dev or (record or {}).get('selected_arm') is not None:
            raise refused('a selected-arm seat was sealed under a config without selected_arm')
        return
    arm = config['selected_arm']
    pin = (config.get('arm_pins') or {}).get(arm) if isinstance(arm, str) else None
    if not isinstance(pin, dict) or record.get('selected_arm') != arm:
        raise refused(f'sealed selected_arm {record.get("selected_arm")!r} is not the config\'s {arm!r} '
                      'with an arm_pins entry')
    if not dev:
        raise refused(f'no seat loaded the selected arm {arm!r}')
    want = {'dev_arm': arm, 'dev_npz_sha256': pin.get('npz_sha256'), 'dev_pt_sha256': pin.get('pt_sha256'),
            'value_npz_sha256': pin.get('npz_sha256')}
    for spec, seat in sorted(dev.items()):
        got = {k: seat.get(k) for k in want}
        if got != want:
            raise refused(f'{spec}: loaded {got}, not the config\'s arm_pins[{arm!r}] {want}')


def admit(config: dict) -> dict | None:
    """The sealed admission record of a DEV config (None for any other config); refuses before any game."""
    if config.get('role') != DEV_ROLE:
        return None
    os.environ[STRICT_ENV] = '1'   # spawned workers inherit it: a policy never falls back during the screen
    selected_arm = bind_selected_arm(config)
    economic = _pin_economic_binding()
    artifacts = check_artifacts(config)
    power = check_power(config)
    stems = {a['stem']: name for name, a in artifacts.items()}
    pinned_npz = {a['npz_sha256'] for a in artifacts.values()}
    specs = sorted({spec for m in config['matchups'] for spec in [m['candidate'], *m['opponents']]})
    policies = {}
    for spec in specs:
        seat = parse_seat(spec)
        if spec == 'plugin:tools.openhex.catanrl:make:openhex-v2' and 'qualification' in config:
            from scripts.joint_greedy import qualified
            policies[spec] = {'qualified_external': qualified(config, spec)}
        elif seat['kind'] == 'plugin' and (seat['module'], seat['factory']) == CATANRL_SEAT:
            # The pinned public catanrl release (tools/openhex/catanrl.py): no artifact stem; its runtime verifies the
            # local checkout, release bundle, compatibility build and (tight-batch) local critic against the pins and
            # the identity it reports is sealed. A missing or differing local install refuses admission.
            from . import catanrl
            if seat['arg'] not in catanrl.VARIANTS:
                raise AdmissionRefused(f'{spec}: unknown catanrl variant {seat["arg"]!r}')
            try:
                policies[spec] = {'catanrl': catanrl.probe(seat['arg'])}
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
                raise AdmissionRefused(f'{spec}: {exc}') from exc
        elif seat['kind'] == 'plugin':
            if seat['arg'] not in stems:
                raise AdmissionRefused(f'{spec}: plugin argument is not a declared artifact stem')
            if seat['module'] == 'tools.openhex.clone':
                from .clone import CloneModel
                CloneModel(ROOT / seat['arg'])   # schema, T9 pin and parity probe
            policies[spec] = {'artifact': stems[seat['arg']]}
        elif seat['kind'] == 'ours':
            from catan_ai.bots import make_policy
            try:
                factory = _diagnostic_factory(seat['policy'])
                policy = factory(0) if factory is not None else make_policy(seat['policy'], 0)
                ident = getattr(policy, 'admission_identity', None)
                ident = dict(ident() if callable(ident) else {})
                meta = getattr(getattr(policy, 'net', None), 'meta', None) or {}
                if meta.get('npz_sha256'):
                    ident['value_npz_sha256'] = meta['npz_sha256']
                setup = getattr(getattr(policy, 'setup_net', None), 'meta', None) or {}
                if setup.get('npz_sha256'):     # P1 seats: the placement net is sealed next to the play net
                    ident['setup_npz_sha256'] = setup['npz_sha256']
                model_hash = getattr(policy, 'model_hash', None)
                if model_hash is not None and model_hash != economic['model_hash']:
                    raise AdmissionRefused(f'{spec}: loaded economic checkpoint {model_hash[:12]}, not the served '
                                           f'binding {economic["model_hash"][:12]}')
                ident['model_hash'] = model_hash
            except (OSError, ValueError) as exc:
                raise AdmissionRefused(f'{spec}: {exc}') from exc
            clone = ident.get('clone_npz_sha256')
            if clone is not None and clone not in pinned_npz:
                raise AdmissionRefused(f'{spec}: loads clone {clone}, not a declared artifact')
            policies[spec] = {'policy': seat['policy'], **ident}
        else:
            policies[spec] = {'native': seat['bot']}
    record = {'artifacts': artifacts, 'economic': economic, 'policies': policies, 'power': power}
    if selected_arm is not None:
        record['selected_arm'] = selected_arm
    check_selected_arm_seal(config, record)
    return record


def check_declared(receipt: dict, name: str | None = None, config: dict | None = None, label: str = 'receipt') -> None:
    """Refuse a DEV receipt unless its sealed matchup is exactly the declaration's entry of that name.

    The name (and ``name``, the key it is filed under, when given), the full candidate and opponent specs, the
    seed block and every game row's seating (``seat_assignment`` of the declared specs) must all match, so a
    receipt of one arm can never be credited to another (Codex HOLD @768e972)."""
    config = receipt.get('config') if config is None else config
    sealed = receipt.get('matchup') or {}
    if name is not None and sealed.get('name') != name:
        raise PairingRefused(f'{label}: filed as {name!r} but its sealed matchup is {sealed.get("name")!r}')
    declared = {m['name']: m for m in (config or {}).get('matchups') or []}.get(sealed.get('name'))
    if declared is None:
        raise PairingRefused(f'{label}: matchup {sealed.get("name")!r} is not in the declaration')
    want = {'name': declared['name'], 'candidate': declared['candidate'], 'opponents': list(declared['opponents'])}
    if sealed != want:
        raise PairingRefused(f'{label}: sealed matchup {sealed} differs from the declared {want}')
    if receipt.get('seeds') != config['seeds'] or (receipt.get('config') or {}).get('seeds') != config['seeds']:
        raise PairingRefused(f'{label}: seed block {receipt.get("seeds")} differs from the declared {config["seeds"]}')
    specs = [want['candidate'], *want['opponents']]
    for row in receipt.get('per_game') or []:
        if row.get('seats') != seat_assignment(specs, row['rotation']):
            raise PairingRefused(f'{label}: game ({row.get("seed")}, {row.get("rotation")}) seated {row.get("seats")}, '
                                 f'not the declared matchup')


def receipt_p95(receipt: dict) -> float | None:
    """Our seats' per-decision p95 (ms); a merged receipt reports the largest shard p95, an upper bound."""
    think = receipt.get('think_ms_ours') or {}
    if 'per_shard' in think:
        values = [t.get('p95') for t in think['per_shard']]
        return None if any(v is None for v in values) else max(values)
    return think.get('p95')


def verdict(config: dict, receipts: dict[str, dict]) -> dict:
    """PASS only if every declared gate passes on its paired receipts (lift, LCB, eligibility, latency, health)."""
    if config.get('role') != DEV_ROLE:
        raise PairingRefused('verdicts are for DEV declarations')
    for name, receipt in receipts.items():
        if receipt.get('config') != config:
            raise PairingRefused(f'{name}: receipt config differs from the declaration')
        check_declared(receipt, name=name, config=config, label=name)
    seals = [r.get('admission') for r in receipts.values()]
    if any(seal is None for seal in seals) or any(seal != seals[0] for seal in seals):
        raise PairingRefused('the receipts of a DEV verdict must share one sealed admission')
    gates = {}
    for g in config['gates']:
        try:
            cand, ctrl = receipts[g['candidate']], receipts[g['control']]
        except KeyError as exc:
            raise PairingRefused(f'gate {g["field"]}: receipt {exc} missing') from exc
        paired = pair(cand, ctrl)
        p = paired['paired']
        p95 = receipt_p95(cand)
        checks = {
            'gate_eligible': bool(p['gate_eligible']),
            'lcb': p['lcb'] > g['min_lcb'],
            'point': g.get('min_point') is None or p['point'] >= g['min_point'],
            'p95_ms': p95 is not None and p95 <= g['max_p95_ms'],
            'rejected_actions': cand['rejected_actions'] <= g.get('max_rejected', 0),
        }
        gates[g['field']] = {'candidate': g['candidate'], 'control': g['control'], 'point': p['point'],
                             'lcb': p['lcb'], 'p95_ms': p95, 'rejected_actions': cand['rejected_actions'],
                             'checks': checks, 'pass': all(checks.values())}
    reported = {}
    for r in config.get('reported') or []:
        key = f'{r["field"]}:{r["candidate"]}'
        try:
            paired = pair(receipts[r['candidate']], receipts[r['control']])
            reported[key] = {'point': paired['paired']['point'], 'lcb': paired['paired']['lcb'],
                             'p95_ms': receipt_p95(receipts[r['candidate']])}
        except (KeyError, PairingRefused) as exc:
            reported[key] = {'error': str(exc)}
    return {'kind': 'openhex-arena-verdict', 'name': config.get('name'), 'gates': gates, 'reported': reported,
            'verdict': 'PASS' if gates and all(g['pass'] for g in gates.values()) else 'FAIL'}
