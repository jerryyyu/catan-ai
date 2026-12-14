"""catanrl-Greedy self-play games as native tiles value rows (experiments/value-data-catanrl-tiles.json).

Input: a sealed catanrl self-play corpus (``openhex-catanrl-corpus-v1``: ``DONE.json`` + ``games.jsonl`` beside the
receipted ``shard-NNNNN.jsonl.gz`` replays). The declaration pins the manifest's SHA-256, its index SHA-256 and the
OpenHex commit; ``openhex_catanrl_value_rows.jobs`` re-verifies every shard receipt, the seed-ordered selection and
each replay's bytes before any game is used.

Native replay (``native_replay``). Each OpenHex replay is run through the pinned reference engine exactly as
``openhex_replay_rows.fold`` does (scripted dice, draws and steals; every emitted event must equal the logged
event), and in lockstep the same game is played in the native engine (``catan_ai.engine.Game`` on the mapped
board, ``turnOrder[i]`` = native seat ``i``) through ``Game.apply`` (full legality). Each OpenHex action's events
become native actions: dice and stolen cards are scripted into the native RNG, a bought development card is moved
to the top of the native deck, a knight's robber hex becomes ``move_robber``, a discard map becomes one native
``discard`` per card in the native discard order, a bank trade becomes ``bank_trade`` per received card, and an
executed domestic trade becomes ``offer_trade`` by the player whose turn it is plus the partner's ``accept_trade``.
Trade proposals, answers and cancellations change no state and are not replayed. After every OpenHex action the
two states must agree on every hand, piece, development card (held, bought this turn, played), knight count, award
holder, robber hex, deck composition and winner, and at the end on the winner. A game that cannot be replayed this
way raises ``NativeReplayError``; the producer refuses the whole run (fail closed) and ``--audit`` measures the
fraction without writing rows.

Rows mirror ``direct_shards._walk`` at ``point=end_turn``: at each seat's real ``end_turn`` (first per (turn, seat)),
counter ``k``, a row when ``k % stride == seed % stride`` (catanrl seed); features
``encode(view, world)`` with ``view = Observation.for_policy(game, seat, policy)`` (the actor-filtered native
observation with the native history) and ``world`` the declared policy's ``_world`` (``UnifiedPlanner._world``,
stateless: bound without loading weights, identity asserted); label: the seat won. ``leaf``/``shared`` are NaN
(no planner readout; ``value_arms`` reads ``x``, ``y``, ``game``). No network runs, so there is no tiles dtype.

Game ids: train corpus index ``i < train_games`` is game ``index_offset + i``; the corpus's own test games (its
declared final test, never trained on) follow as ``index_offset + train_games + j``. Other corpus games (later
train games beyond the budget) are verified and skipped.

    scripts/cython_run.py -- .venv/bin/python scripts/catanrl_value_rows.py \\
        --config experiments/value-data-catanrl-tiles.json --corpus <corpus> --shards <shards> --out runs/<root>
    .venv/bin/python scripts/catanrl_value_rows.py --audit <games.jsonl> [--limit N]   # fidelity + timing only
"""
from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'src', ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from scripts.openhex_replay_rows import DERIVED, FoldError, ScriptedRng, action_for, check_invariants, static_board, write_shard  # noqa: E402

SEAT_BOTS = {f'greedy-seat-{seat}': seat for seat in range(4)}
OH_RESOURCE = {'wood': 'lumber', 'brick': 'brick', 'sheep': 'wool', 'wheat': 'grain', 'ore': 'ore'}
OH_DEV = {'knight': 'knight', 'victoryPoint': 'victory_point', 'roadBuilding': 'road_building',
          'yearOfPlenty': 'year_of_plenty', 'monopoly': 'monopoly'}
NATIVE_DECK = ['knight'] * 14 + ['victory_point'] * 5 + ['monopoly', 'year_of_plenty', 'road_building'] * 2
# Events that change no native state: trade negotiation without an exchange, and outcomes the native engine derives.
NO_STATE = frozenset({'tradeProposed', 'tradeAccepted', 'tradeRejected', 'tradeAnswerWithdrawn', 'tradeCancelled'})
DONE_KIND = 'catanrl-native-value-shards-v1'
POINTS = ('end_turn', 'setup')  # setup: experiments/value-data-catanrl-setup.json (P15)
SETUP_DECISIONS = 8


class NativeReplayError(ValueError):
    pass


class NativeRng:
    """Native engine RNG answering with the logged dice and stolen card."""

    def __init__(self):
        self.queue = []

    def randint(self, a, b):
        if not self.queue:
            raise NativeReplayError('native engine drew a die the log does not have')
        v = self.queue.pop(0)
        if not a <= v <= b:
            raise NativeReplayError(f'logged die {v} outside {a}..{b}')
        return v

    def choice(self, seq):
        if not self.queue:
            raise NativeReplayError('native engine drew a card the log does not have')
        v = self.queue.pop(0)
        if v not in seq:
            raise NativeReplayError(f'logged steal {v} is not in the victim hand')
        return v

    def shuffle(self, seq):
        raise NativeReplayError('native engine shuffled during replay')


def policy_world(policy):
    """(world_of, policy stub) for the declared policy, without loading its weights."""
    from catan_ai.unified_planner import UnifiedPlanner
    if policy != 'planner_pv2_tiles_p1et_t12dev_explore':
        raise ValueError(f'no world binding is declared for policy {policy!r}')
    from catan_ai.openhex_p1et_t12 import P1ETT12DevPlanner
    if P1ETT12DevPlanner._world is not UnifiedPlanner._world or not P1ETT12DevPlanner.needs_history:
        raise RuntimeError('the declared policy world or history changed; re-derive the row pipeline')
    stub = object.__new__(P1ETT12DevPlanner)
    return (lambda view: UnifiedPlanner._world(stub, view)), stub


# ------------------------------------------------------------------------------------------------- native replay
class NativeTable:
    """The native game kept in lockstep with the reference engine."""

    def __init__(self, replay):
        from catan_ai.engine import Game, Player
        from tools.openhex.board import cube, engine_board
        from tools.openhex.state import Seats
        self.board_json = static_board(replay)
        board, self.bmap = engine_board(self.board_json)
        self.seats = Seats(replay['turnOrder'])
        self.cube = cube
        self.rng = NativeRng()
        robber = self.bmap.hex_to_tile[cube(replay['board']['robber'])]
        self.game = Game(board, [Player(self.seats.color(s)) for s in range(4)], self.rng, robber_tile=robber,
                         deck=list(NATIVE_DECK))
        self.game._road_lengths_synced = True
        self.discards = {}
        self.final_robber = None

    def seat(self, color):
        return self.seats.engine(color)

    def vertex(self, v):
        return self.bmap.vertex_to_engine[self.cube(v)]

    def edge(self, vertices):
        return list(self.bmap.edge(vertices))

    def apply(self, seat, action):
        from catan_ai.engine import IllegalAction
        if self.game.current != seat:
            raise NativeReplayError(f'{action["type"]} by seat {seat}, native current is {self.game.current}'
                                    f' ({self.game.phase})')
        try:
            self.game.apply(seat, action)
        except IllegalAction as exc:
            raise NativeReplayError(f'native engine refused {action}: {exc}') from exc
        if self.rng.queue:
            raise NativeReplayError(f'scripted native draws {self.rng.queue} unused')

    def drain_discards(self):
        g = self.game
        while g.phase == 'discard' and self.discards.get(g.current):
            self.apply(g.current, {'type': 'discard', 'resource': self.discards[g.current].pop(0)})

    def event(self, e, on_end_turn):
        """Apply one logged event; ``on_end_turn(seat)`` sees the state before a native end_turn."""
        from catan_ai.engine import Resource
        kind = e['type']
        if kind in DERIVED or kind in NO_STATE:
            return
        g = self.game
        seat = self.seat(e['player']) if e.get('player') else None
        if kind in ('setupSettlementPlaced', 'settlementBuilt'):
            self.apply(seat, {'type': 'build_settlement', 'vertex': self.vertex(e['vertex'])})
        elif kind == 'cityBuilt':
            self.apply(seat, {'type': 'build_city', 'vertex': self.vertex(e['vertex'])})
        elif kind in ('setupRoadPlaced', 'roadBuilt', 'freeRoadPlaced'):
            self.apply(seat, {'type': 'build_road', 'edge': self.edge(e['vertices'])})
        elif kind == 'diceRolled':
            self.rng.queue = [e['die1'], e['die2']]
            self.apply(seat, {'type': 'roll'})
        elif kind == 'resourcesDiscarded':
            if seat in self.discards and self.discards[seat]:
                raise NativeReplayError(f'seat {seat} discarded twice')
            self.discards[seat] = [OH_RESOURCE[r] for r, n in sorted(e['resources'].items()) for _ in range(n)]
            if g.phase != 'discard' or seat not in g.discard_remaining or g.discard_remaining[seat] != len(self.discards[seat]):
                raise NativeReplayError(f'seat {seat} discarded {len(self.discards[seat])}, native owes '
                                        f'{dict(g.discard_remaining)} ({g.phase})')
            self.drain_discards()
        elif kind == 'robberMoved':
            self.apply(seat, {'type': 'move_robber', 'tile': self.bmap.hex_to_tile[self.cube(e['location'])]})
        elif kind == 'knightPlayed':
            if not e.get('location'):
                raise NativeReplayError('knight played without a robber hex')
            tile = self.bmap.hex_to_tile[self.cube(e['location'])]
            self.apply(seat, {'type': 'play_development', 'card': 'knight'})
            if g.winner is not None:
                # The army award won the game at the knight itself; OpenHex still places the robber in that
                # action and nothing follows. No row can see the robber of a finished game.
                self.final_robber = tile
            else:
                self.apply(seat, {'type': 'move_robber', 'tile': tile})
        elif kind == 'resourceStolen':
            self.rng.queue = [Resource(OH_RESOURCE[e['resource']])]
            self.apply(seat, {'type': 'steal', 'victim': self.seat(e['target'])})
        elif kind == 'nothingToSteal':
            if g.phase == 'steal':
                raise NativeReplayError('OpenHex stole nothing where the native engine must steal')
        elif kind == 'turnEnded':
            on_end_turn(seat)
            self.apply(seat, {'type': 'end_turn'})
        elif kind == 'devCardBought':
            card = OH_DEV[e['card']]
            deck = g.deck
            if card not in deck:
                raise NativeReplayError(f'native deck has no {card}')
            at = len(deck) - 1 - deck[::-1].index(card)
            deck[at], deck[-1] = deck[-1], deck[at]
            self.apply(seat, {'type': 'buy_development'})
        elif kind == 'roadBuildingPlayed':
            self.apply(seat, {'type': 'play_development', 'card': 'road_building'})
        elif kind == 'yearOfPlentyPlayed':
            names = [OH_RESOURCE[r] for r in e['resources']]
            order = [r.value for r in Resource]
            self.apply(seat, {'type': 'play_development', 'card': 'year_of_plenty',
                              'resources': sorted(names, key=order.index)})
        elif kind == 'monopolyPlayed':
            self.apply(seat, {'type': 'play_development', 'card': 'monopoly', 'resource': OH_RESOURCE[e['resource']]})
        elif kind == 'bankTradeExecuted':
            self.bank_trade(seat, e)
        elif kind == 'tradeExecuted':
            self.domestic_trade(seat, e)
        else:
            raise NativeReplayError(f'no native action replays a logged {kind} event')

    def bank_trade(self, seat, e):
        from catan_ai.engine import Resource
        gives = []
        for r, n in e['offering'].items():
            rate = self.game.trade_rate(seat, Resource(OH_RESOURCE[r]))
            if n % rate:
                raise NativeReplayError(f'bank trade of {n} {r} at native rate {rate}')
            gives += [OH_RESOURCE[r]] * (n // rate)
        gets = [OH_RESOURCE[r] for r, n in e['requesting'].items() for _ in range(n)]
        if len(gives) != len(gets):
            raise NativeReplayError(f'bank trade {e["offering"]} for {e["requesting"]} is not native-rated')
        for give, get in zip(gives, gets):
            self.apply(seat, {'type': 'bank_trade', 'give': give, 'receive': get})

    def domestic_trade(self, seat, e):
        partner = self.seat(e['partner'])
        give = {OH_RESOURCE[r]: n for r, n in e['offering'].items() if n}
        receive = {OH_RESOURCE[r]: n for r, n in e['requesting'].items() if n}
        owner = self.game.current
        if seat != owner:  # a counter-offer: the player whose turn it is gives what the creator requested
            if partner != owner:
                raise NativeReplayError('a domestic trade without the player whose turn it is')
            seat, partner, give, receive = owner, seat, receive, give
        self.apply(seat, {'type': 'offer_trade', 'recipient': partner, 'give': give, 'receive': receive})
        self.apply(partner, {'type': 'accept_trade'})

    def compare(self, state_json):
        """Refuse any difference between the native game and the reference state."""
        g, cube = self.game, self.cube
        pieces = state_json['board']
        want = [{'settlements': set(), 'cities': set(), 'roads': set()} for _ in range(4)]
        for b in pieces.get('settlements', []):
            want[self.seat(b['player'])]['settlements'].add(self.bmap.vertex_to_engine[cube(b['vertex'])])
        for b in pieces.get('cities', []):
            want[self.seat(b['player'])]['cities'].add(self.bmap.vertex_to_engine[cube(b['vertex'])])
        for r in pieces.get('roads', []):
            want[self.seat(r['player'])]['roads'].add(tuple(self.bmap.edge(r['vertices'])))
        problems = []
        for p in state_json['players']:
            s = self.seat(p['color'])
            mine = g.players[s]
            hand = {OH_RESOURCE[r]: n for r, n in (p.get('hand') or {}).items() if n}
            have = {r.value: n for r, n in mine.resources.items() if n}
            if hand != have:
                problems.append(f'seat {s} hand {have} != {hand}')
            for key in ('settlements', 'cities', 'roads'):
                native = set(getattr(mine, key)) if key != 'roads' else {tuple(sorted(e)) for e in mine.roads}
                if native != want[s][key]:
                    problems.append(f'seat {s} {key} differ')
            held = Counter({OH_DEV[c]: n for c, n in (p.get('devCards') or {}).items() if n})
            fresh = Counter({OH_DEV[c]: n for c, n in (p.get('devCardsBoughtThisTurn') or {}).items() if n})
            native_held = Counter(c for c, _ in mine.development)
            native_fresh = Counter(c for c, bought in mine.development if bought >= g.turn)
            if native_held != held:  # OpenHex devCards already include the cards bought this turn
                problems.append(f'seat {s} development {dict(native_held)} != {dict(held)}')
            if native_fresh != fresh:
                problems.append(f'seat {s} bought-this-turn {dict(native_fresh)} != {dict(fresh)}')
            if mine.knights != int(p.get('knightsPlayed', 0)):
                problems.append(f'seat {s} knights {mine.knights} != {p.get("knightsPlayed")}')
        deck = Counter({OH_DEV[c]: n for c, n in (state_json.get('devCardDeck') or {}).items() if n})
        if Counter(g.deck) != deck:
            problems.append(f'deck {dict(Counter(g.deck))} != {dict(deck)}')
        for key, holder in (('longestRoadPlayer', g.longest_road_holder), ('largestArmyPlayer', g.largest_army_holder)):
            color = state_json.get(key)
            if (None if color is None else self.seat(color)) != holder:
                problems.append(f'{key} {holder} != {color}')
        robber = pieces.get('robber', pieces.get('robberHex'))
        if self.bmap.hex_to_tile[cube(robber)] != (g.robber_tile if self.final_robber is None else self.final_robber):
            problems.append('robber hex differs')
        winner = state_json.get('winner')
        if (None if winner is None else self.seat(winner)) != g.winner:
            problems.append(f'winner {g.winner} != {winner}')
        if not state_json.get('pendingAction') and g.phase in ('roll', 'actions') and \
                self.seat(state_json['currentPlayer']) != g.current:
            problems.append(f'current {g.current} != {state_json["currentPlayer"]}')
        if problems:
            raise NativeReplayError('; '.join(problems[:6]))


def native_replay(replay, on_end_turn=None, on_compared=None):
    """Replay ``replay`` in the reference and native engines in lockstep; returns the finished native Game.

    ``on_end_turn(game, seat)`` sees the native game just before each native end_turn; ``on_compared(table,
    state_json, j)`` (tests) sees each agreed pair after the action whose primary event is ``j``."""
    from tools.openhex.client import reference
    oh = reference()
    from openhex.json_codec import _event_to_json, game_log_from_json, to_json
    config, _, turn_order, _ = game_log_from_json(replay)
    state = oh.GameState.new_game(config, game_log_from_json(replay)[1], turn_order)
    rng = ScriptedRng()
    engine = oh.OpenHexEngine(rng=rng)
    table = NativeTable(replay)
    hook = (lambda seat: on_end_turn(table.game, seat)) if on_end_turn else (lambda seat: None)
    events = replay['events']
    i = 0
    while i < len(events):
        if state.winner is not None:
            raise FoldError(f'{len(events) - i} logged events after the game was won')
        j = i
        while j < len(events) and events[j]['type'] == 'tradeCancelled' and events[j].get('reason') == 'currentPlayerMoved':
            j += 1
        if j == len(events) or events[j]['type'] in DERIVED:
            raise FoldError(f'event {j}: no action precedes {events[min(j, len(events) - 1)]["type"]}')
        action, draws = action_for(oh, events[j], state)
        rng.queue = list(draws)
        result = engine.execute_action(state, action)
        if not result.success:
            raise FoldError(f'event {j}: the reference engine refused {action.type}: {result.error}')
        if rng.queue:
            raise FoldError(f'event {j}: logged draws {rng.queue} unused')
        made = [_event_to_json(ev) for ev in result.events]
        if made != events[i:i + len(made)]:
            raise FoldError(f'event {i}: engine emitted {made[:4]}, the log has {events[i:i + 4]}')
        try:
            for e in made:
                table.event(e, hook)
            after = to_json(result.state)
            table.compare(after)
        except NativeReplayError as exc:
            raise NativeReplayError(f'event {j} ({events[j]["type"]}): {exc}') from exc
        if on_compared is not None:
            on_compared(table, after, j)
        state = result.state
        check_invariants(oh, state)
        i += len(made)
    if state.winner is None or table.game.winner != table.seat(state.winner.value):
        raise NativeReplayError(f'native winner {table.game.winner} != reference {state.winner}')
    return table.game, table.seats


def game_rows(replay, stride, world_of, policy_stub, point='end_turn'):
    """(rows, stats): rows (turn, seat, botId, features, won) at the strided native end_turn handoffs, or with
    ``point='setup'`` (stride 1) after each of the 8 setup settlements from the placing seat's view (turn 0), as
    ``direct_shards._walk`` at ``point=setup``: the native state after the OpenHex setupSettlementPlaced action
    has been applied and compared."""
    from catan_ai.encoding import encode
    from catan_ai.observation import Observation
    if point not in POINTS or (point == 'setup' and stride != 1):
        raise ValueError(f'point {point!r} stride {stride} is not a declared row point')
    offset = replay['seed'] % stride
    seen, raw = set(), []
    k = 0

    def on_compared(table, _state_json, j):
        nonlocal k
        event = replay['events'][j]
        if event['type'] != 'setupSettlementPlaced':
            return
        seat, game = table.seat(event['player']), table.game
        if game.phase != 'setup_road' or game.current != seat:
            raise NativeReplayError(f'event {j}: setup settlement left native phase {game.phase} seat {game.current}')
        view = Observation.for_policy(game, seat, policy_stub)
        raw.append((0, seat, np.asarray(encode(view, world_of(view)), dtype=np.float16)))
        k += 1

    def on_end_turn(game, seat):
        nonlocal k
        if game.phase != 'actions' or (game.turn, seat) in seen:
            return
        seen.add((game.turn, seat))
        if k % stride == offset:
            view = Observation.for_policy(game, seat, policy_stub)
            raw.append((game.turn, seat, np.asarray(encode(view, world_of(view)), dtype=np.float16)))
        k += 1

    started = time.perf_counter()
    if point == 'setup':
        game, seats = native_replay(replay, None, on_compared)
        if k != SETUP_DECISIONS:
            raise NativeReplayError(f'{k} setup settlements')
    else:
        game, seats = native_replay(replay, on_end_turn)
    bots = {p['color']: p['botId'] for p in replay['players']}
    if bots[seats.color(game.winner)] != replay['winnerBotId']:
        raise NativeReplayError('native winner is not the logged winner bot')
    rows = [(turn, seat, bots[seats.color(seat)], x, int(seat == game.winner)) for turn, seat, x in raw]
    return rows, {('setups' if point == 'setup' else 'end_turns'): k, 'rows': len(rows), 'turns': game.turn, 'winner': game.winner,
                  'seconds': time.perf_counter() - started}


# ------------------------------------------------------------------------------------------------- producer
def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if cfg.get('producer') != 'scripts/catanrl_value_rows.py' or cfg.get('point') not in POINTS:
        raise ValueError('not a catanrl native value-row declaration')
    if cfg['point'] == 'setup' and cfg.get('stride') != 1:
        raise ValueError('setup rows are stride 1')
    return cfg


def selected(cfg, corpus, shards):
    """(game id, record, raw replay bytes) for the declared train budget and the corpus test games, verified."""
    from scripts.artifact_guard import sha256
    from scripts.openhex_catanrl_value_rows import jobs
    pin, = cfg['roots']
    manifest_path = corpus / 'DONE.json'
    if sha256(manifest_path) != pin['corpus_done_sha256']:
        raise ValueError('corpus manifest differs from the pinned DONE.json')
    manifest = json.loads(manifest_path.read_bytes())
    if (manifest['kind'] != 'openhex-catanrl-corpus-v1' or manifest['index_sha256'] != pin['index_sha256']
            or manifest['split'] != pin['corpus_split'] or manifest['identity']['openhex']['commit'] != pin['openhex_commit']):
        raise ValueError('corpus manifest differs from the declared source')
    lo, n_train = cfg['split']['train']
    t_lo, n_test = cfg['split']['test']
    c_test_lo, c_test_n = manifest['split']['test']
    if t_lo != lo + n_train or n_test != c_test_n or n_train > manifest['split']['train'][1]:
        raise ValueError('declared split is not the train budget followed by the corpus test games')
    for record, raw in jobs(corpus, shards, manifest):
        if record['split'] == 'train' and record['index'] < n_train:
            yield lo + record['index'], record, raw
        elif record['split'] == 'test':
            yield t_lo + record['index'] - c_test_lo, record, raw


def convert_shard(out, split, number, block, items, stride, policy, point='end_turn'):
    world_of, stub = policy_world(policy)
    results = []
    for game_id, record, raw in items:
        replay = json.loads(raw)
        if replay['seed'] != record['seed'] or hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError(f'{record["id"]}: replay differs from its index record')
        try:
            rows, stats = game_rows(replay, stride, world_of, stub, point)
        except (FoldError, NativeReplayError) as exc:
            raise NativeReplayError(f'{record["id"]} (game {game_id}): {exc}') from exc
        results.append({'index': game_id, 'id': record['id'], 'sha256': record['sha256'], 'skip': None,
                        'rows': rows, 'stats': stats})
    sidecar = write_shard(np, out, split, number, block, results, SEAT_BOTS, compressed=True)
    return f'{split}-{number:04d}', sidecar['npz_sha256'], sidecar['rows'], sum(r['stats']['seconds'] for r in results)


def run(cfg, corpus, shards, out, workers):
    from artifact_guard import producer_provenance
    from catan_ai.engine import BACKEND
    from scripts.openhex_build import verify
    from tools.openhex.arena import source_revision
    if cfg.get('status') != 'ready':
        raise ValueError(f'declaration status is {cfg.get("status")!r}; only "ready" may produce rows')
    source = source_revision()
    if BACKEND != 'cython' or source['dirty']:
        raise ValueError('a clean Cython producer is required')
    engine = verify()
    if engine['commit'] != cfg['roots'][0]['openhex_commit']:
        raise ValueError('reference engine differs from the declared OpenHex commit')
    policy_world(cfg['world_policy'])
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    size = cfg['shard_games']
    pending = selected(cfg, corpus, shards)
    written, rows, replay_s = {}, {'train': 0, 'test': 0}, 0.0
    running = set()

    def collect(mode):
        nonlocal replay_s
        finished, waiting = concurrent.futures.wait(running, return_when=mode)
        for future in finished:
            stem, digest, count, seconds = future.result()
            written[stem], replay_s = digest, replay_s + seconds
            rows[stem.split('-')[0]] += count
        return waiting

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for split in ('train', 'test'):
            lo, n = cfg['split'][split]
            for start in range(0, n, size):
                block = (lo + start, lo + min(start + size, n) - 1)
                items = [next(pending) for _ in range(block[1] - block[0] + 1)]
                if [g for g, _, _ in items] != list(range(block[0], block[1] + 1)):
                    raise ValueError(f'{split}: games out of declared order at {block}')
                running.add(pool.submit(convert_shard, out, split, start // size, block, items,
                                        cfg['stride'], cfg['world_policy'], cfg['point']))
                if len(running) >= workers:  # bounded: at most one shard of replay bytes queued per worker
                    running = collect(concurrent.futures.FIRST_COMPLETED)
        collect(concurrent.futures.ALL_COMPLETED)
    if next(pending, None) is not None or source_revision() != source:
        raise ValueError('surplus corpus games or the producer changed during conversion')
    keys = ('roots', 'point', 'stride', 'max_turns', 'shard_games', 'split')
    done = {'kind': DONE_KIND, 'config': {k: cfg.get(k) for k in keys}, 'declaration': cfg, 'corpus': cfg['roots'][0],
            'openhex': engine, 'shards': written, 'rows': rows, 'native_replay_failures': 0,
            'arrays_sha256': hashlib.sha256(''.join(written[k] for k in sorted(written)).encode()).hexdigest(),
            'replay_cpu_s': replay_s, 'elapsed_s': time.monotonic() - started, 'provenance': producer_provenance()}
    with (out / 'DONE.json').open('x') as stream:
        json.dump(done, stream, indent=1)
    return done


def audit(games, limit, stride, policy, point='end_turn'):
    """Native replay fidelity and cost on archived replays (one JSON line each); writes nothing."""
    world_of, stub = policy_world(policy)
    report = {'games': 0, 'faithful': 0, 'failures': {}, 'rows': 0, 'end_turns': 0, 'seconds': 0.0}
    with Path(games).open() as stream:
        for line in stream:
            if report['games'] == limit:
                break
            replay = json.loads(line)
            report['games'] += 1
            try:
                rows, stats = game_rows(replay, stride, world_of, stub, point)
            except (FoldError, NativeReplayError) as exc:
                report['failures'][str(replay.get('seed', replay.get('gameId')))] = f'{type(exc).__name__}: {exc}'
                continue
            report['faithful'] += 1
            report['rows'] += stats['rows']
            report['end_turns'] += stats.get('end_turns', 0)
            report['seconds'] += stats['seconds']
    if report['faithful']:
        report['rows_per_game'] = report['rows'] / report['faithful']
        report['seconds_per_game'] = report['seconds'] / report['faithful']
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', type=Path, default=ROOT / 'experiments' / 'value-data-catanrl-tiles.json')
    parser.add_argument('--corpus', type=Path)
    parser.add_argument('--shards', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--audit', type=Path, help='measure native replay fidelity and cost on a games.jsonl')
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.audit:
        print(json.dumps(audit(args.audit, args.limit, cfg['stride'], cfg['world_policy'], cfg['point']), indent=1))
        return 0
    if not (args.corpus and args.shards and args.out):
        parser.error('--corpus, --shards and --out are required unless --audit')
    done = run(cfg, args.corpus, args.shards, args.out, args.workers)
    print(json.dumps({k: done[k] for k in ('rows', 'arrays_sha256', 'elapsed_s')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
