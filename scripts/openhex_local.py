"""Play full 4-player OpenHex games locally on the pinned reference engine through the bridge.

Our policy plays every seat it holds through ``tools.openhex.client.SeatDriver`` on a
``LocalTable``: the daemon's exact path (filtered state JSON -> reconstruct -> policy -> translate
-> ``OpenHexEngine.execute_action``), with the ladder's 4p config (10 VP, discard limit 7, normal
robber, random dice; ``services/game_manager.py``).

``--opponents random``: our policy in one seat that rotates through all four turn-order positions
(game ``g`` seats it at position ``g % 4``) against three native OpenHex random bots
(``NativeRandomBot``: uniform over reference-engine-valid moves with a build preference; they also
propose, answer and confirm player trades). ``--opponents self``: our policy in all four seats.

Prints (and writes with ``--out``) a JSON receipt: config, source revision, the pinned open-hex
commit, per-game outcomes, wins by seat position, a Wilson 95% interval on our win rate, truncations,
rejected actions, fallbacks, decisions, think-time p50/p95 and elapsed time.
"""
from __future__ import annotations

import argparse
import json
import shutil
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from tools.openhex.client import LADDER_4P, LocalTable, SeatDriver, reference  # noqa: E402
from tools.openhex.decide import Bridge  # noqa: E402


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


def play(games: int, policy: str, opponents: str, seed: int, *, record: Path | None = None,
         max_actions: int = 5000, factory=None, log=None) -> dict:
    from scripts.openhex_build import verify
    pinned = verify()
    reference()
    started = time.time()
    rows, stats = [], {'decisions': 0, 'rejected': 0, 'fallbacks': 0, 'defaults': 0, 'offers': 0,
                       'offers_confirmed': 0, 'offers_cancelled': 0, 'offers_closed': 0, 'answers': 0, 'errors': 0}
    think, rejections = [], []
    wins_by_position = [0, 0, 0, 0]
    games_by_position = [0, 0, 0, 0]
    ours_won = truncated = 0
    for g in range(games):
        game_seed = seed * 1_000_003 + g
        table = LocalTable(game_seed, max_actions=max_actions)
        position = g % 4
        ours = table.colors if opponents == 'self' else [table.colors[position]]
        drivers = {}
        for i, color in enumerate(table.colors):
            if color in ours:
                bridge = Bridge(policy, seed=game_seed * 4 + i, factory=factory)
                game_id = f'local-{game_seed}-{color}'
                if record and (record / game_id).exists():
                    shutil.rmtree(record / game_id)  # a fresh local game, not a resumed one
                driver = SeatDriver(table.client(color), bridge, game_id,
                                    record_dir=(record / game_id) if record else None, log=log)
                if record:
                    (record / game_id / 'meta.json').write_text(json.dumps(
                        {'policy': policy, 'seed': game_seed * 4 + i, 'game_id': game_id}))
                table.seats[color] = drivers[color] = driver
            else:
                table.seats[color] = NativeRandomBot(table, color, game_seed * 4 + i)
        t0 = time.time()
        outcome = table.play()
        if outcome['winner'] is None:
            truncated += 1
        for d in drivers.values():
            audit = d.audit()  # the table's action log: every successful move of our seat is one we submitted
            if audit['timeouts'] != 0 or not audit['log_verified']:
                raise RuntimeError(f'action-log audit failed for {d.game_id}: {audit}')
            for k in stats:
                stats[k] += d.stats.get(k, 0)
            think += d.stats['think_ms']
            rejections += d.stats['rejections']
        winner_position = table.colors.index(outcome['winner']) if outcome['winner'] else None
        if opponents != 'self':
            games_by_position[position] += 1
            if outcome['winner'] == ours[0]:
                ours_won += 1
                wins_by_position[position] += 1
        elif winner_position is not None:
            wins_by_position[winner_position] += 1
        rows.append({'game': g, 'seed': game_seed, 'turn_order': table.colors, 'ours': ours,
                     'our_position': position if opponents != 'self' else None, 'winner': outcome['winner'],
                     'winner_position': winner_position, 'actions': outcome['actions'], 'turns': outcome['turns'],
                     'vp': outcome['vp'], 'seconds': round(time.time() - t0, 2)})
        if log:
            log(json.dumps(rows[-1]))
    receipt = {
        'kind': 'openhex-local', 'config': {'games': games, 'policy': policy, 'opponents': opponents, 'seed': seed,
                                            'max_actions': max_actions, 'ladder_config': LADDER_4P,
                                            'seat_rotation': 'game g: our seat at turn-order position g % 4'
                                            if opponents != 'self' else 'all four seats'},
        'source': source_revision(), 'openhex': pinned,
        'games': games, 'truncated': truncated,
        'wins_by_seat_position': wins_by_position,
        'decisions': stats['decisions'], 'rejected_actions': stats['rejected'], 'fallbacks': stats['fallbacks'],
        'defaults': stats['defaults'], 'bridge_errors': stats['errors'],
        'trades': {k: stats[k] for k in ('offers', 'offers_confirmed', 'offers_cancelled', 'offers_closed', 'answers')},
        'think_ms_p50': percentile(think, .5), 'think_ms_p95': percentile(think, .95),
        'think_ms_max': max(think) if think else None,
        'rejections': rejections[:20], 'elapsed_s': round(time.time() - started, 1), 'per_game': rows,
    }
    if opponents != 'self':
        receipt['our_wins'] = ours_won
        receipt['games_by_seat_position'] = games_by_position
        receipt['our_win_rate'] = round(ours_won / games, 4) if games else None
        receipt['our_win_rate_wilson95'] = wilson(ours_won, games)
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--games', type=int, default=30)
    parser.add_argument('--policy', default='planner_pv2_tiles_va_t9')
    parser.add_argument('--opponents', choices=('random', 'self'), default='random')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--max-actions', type=int, default=5000)
    parser.add_argument('--record', type=Path, help='record every seat driver (snapshots, decisions) under this dir')
    parser.add_argument('--out', type=Path, help='also write the receipt here')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)
    log = None if args.quiet else (lambda msg: print(msg, file=sys.stderr, flush=True))
    receipt = play(args.games, args.policy, args.opponents, args.seed, record=args.record,
                   max_actions=args.max_actions, log=log)
    text = json.dumps(receipt, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + '\n')
    summary = {k: v for k, v in receipt.items() if k not in ('per_game', 'rejections')}
    print(json.dumps(summary, indent=2))
    return 0 if receipt['rejected_actions'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
