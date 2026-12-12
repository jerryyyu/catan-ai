"""Value-training rows from the public OpenHex 4-player replay archive, as the ladder bridge sees them.

Input: the archive fetched from openhex.io (``index.jsonl``: the game index; ``replays/<id>.json``: ``GET
/api/games/<id>/replay``, a full-information event log). Selection (``select``): 4-player games the index marks
``completed`` under the declared config, whose replay is present, ``completed`` and names a winner; everything else
is listed with its reason, never dropped silently. Games are sorted by id; a game is a test game when the first byte
of ``sha256(id)`` is below the declared threshold. Train games take indices ``offset, offset+1, ...`` in id order
and test games follow, so both splits are contiguous ``[first, count]`` blocks (``train_value_v2.shards``).

Fold (``fold``). The replay has no action list, so each event's action is rebuilt (``action_for``) and executed by
the pinned reference engine (``OpenHexEngine.execute_action``: full validation) with a scripted RNG that returns the
logged dice, development card and stolen card. Every event the engine emits must equal the logged event, in order;
after every action, bank + hands = 19 per resource, and the development cards (deck + held + played) = the standard
deck. At the end the engine must have declared the logged winner, whose recomputed VP (``GameState.compute_vp``) is
at least the target. A game failing any check keeps its index, contributes no rows and is listed with the reason.

Rows. At every ``turnEnded`` the state just before the turn-ending action (standing offers closed; the ender's
dice and cards bought this turn still set) is serialized with the reference codec and, for each seat still in play,
put through the server's view code (``filter_state_for_player``, ``strip_static_board``,
``convert_state_field_names``; ``LocalTable.view``), the bridge's ``reconstruct`` (decision ``actions``) and the
served planner's card-counted world (``UnifiedPlanner._world``, which the served T9 inherits) into
``encoding.encode`` (encoder v2, 1,324 features), the call ``reencode_v2.py`` makes for the value rows. Label: the
seat's bot won. The features see only the seat's filtered view (tests: scrambled opponent cards leave rows equal).

Output: ``reencode_v2.py``'s shard format (float16 ``x``, ``y``, ``game``, ``leaf``/``shared`` as NaN: no planner
leaf here; extra arrays ``seat``, ``turn``, ``bot``), sidecars with every source replay's SHA-256, ``DONE.json``
with the declaration, the selection, skipped games and per-bot counts.

    openhex_replay_rows.py --archive <archive> --config experiments/openhex-rows-v1.json --out runs/openhex-rows-v1
    openhex_replay_rows.py --archive <archive> --config experiments/openhex-rows-v1.json --plan   # selection only
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from tools.openhex.client import hidden_info, reference  # noqa: E402
from tools.openhex.decide import POLICY  # noqa: E402
from tools.openhex.state import reconstruct  # noqa: E402

DERIVED = frozenset({'setupResourcesGranted', 'resourcesProduced', 'longestRoadAwarded', 'largestArmyAwarded',
                     'gameWon'})


class FoldError(ValueError):
    pass


def text_sha256(lines) -> str:
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def is_test(game_id: str, threshold: int) -> bool:
    return hashlib.sha256(game_id.encode()).digest()[0] < threshold


# ------------------------------------------------------------------------------------------------- selection
def select(archive: Path, cfg: dict) -> dict:
    """The declared game set: ordered ids (train then test), their indices, and every excluded game with a reason."""
    want = cfg['openhex']
    excluded, chosen = {}, []
    for line in (archive / 'index.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get('mode') != want['mode']:
            continue
        gid = g['id']
        if g.get('status') != 'completed':
            excluded[gid] = f'index status {g.get("status")}'
            continue
        if json.loads(g.get('configJson') or '{}') != want['config']:
            excluded[gid] = 'config differs from the declared config'
            continue
        path = archive / 'replays' / f'{gid}.json'
        if not path.exists():
            excluded[gid] = 'replay not in the archive'
            continue
        replay = json.loads(path.read_bytes())
        if replay.get('status') != 'completed' or not replay.get('winnerBotId'):
            excluded[gid] = f'replay status {replay.get("status")} winner {replay.get("winnerBotId")}'
            continue
        if replay.get('config') != want['config'] or len(replay.get('turnOrder') or []) != 4:
            excluded[gid] = 'replay config or seat count differs from the declared config'
            continue
        chosen.append(gid)
    if len(set(chosen)) != len(chosen):
        raise ValueError('duplicate game ids in the index')
    chosen.sort()
    thr = want['test_first_byte_below']
    train = [g for g in chosen if not is_test(g, thr)]
    test = [g for g in chosen if is_test(g, thr)]
    lo = want['index_offset']
    return {'train': train, 'test': test, 'ids': train + test, 'first_index': lo,
            'split': {'train': [lo, len(train)], 'test': [lo + len(train), len(test)]},
            'game_ids_sha256': text_sha256(chosen), 'test_ids_sha256': text_sha256(test),
            'excluded': dict(sorted(excluded.items()))}


def check_declaration(cfg: dict, sel: dict) -> None:
    root = cfg['roots'][0]
    got = {'games': len(sel['ids']), 'game_ids_sha256': sel['game_ids_sha256'], 'test_ids_sha256': sel['test_ids_sha256']}
    differ = {k: (root.get(k), v) for k, v in got.items() if root.get(k) != v}
    if differ or cfg['split'] != sel['split']:
        raise ValueError(f'archive selection differs from the declaration: {differ or ""} split {sel["split"]}')


# ------------------------------------------------------------------------------------------------- fold
class ScriptedRng:
    """The reference engine's RNG, answering with the logged outcomes (dice, drawn card, stolen card)."""

    def __init__(self):
        self.queue = []

    def randint(self, a, b):
        if not self.queue:
            raise FoldError('engine drew a die the log does not have')
        v = self.queue.pop(0)
        if not a <= v <= b:
            raise FoldError(f'logged die {v} outside {a}..{b}')
        return v

    def choice(self, seq):
        if not self.queue:
            raise FoldError('engine drew a card the log does not have')
        v = self.queue.pop(0)
        if v not in seq:
            raise FoldError(f'logged draw {v} is not available ({sorted(set(map(str, seq)))})')
        return v


def action_for(oh, e: dict, s):
    """(Action, scripted draws) that produces the logged primary event ``e`` in state ``s``."""
    from openhex.json_codec import _hex_from_json, _resource_map_from_json, _vertex_from_json
    A, C, R, D = oh.Action, oh.PlayerColor, oh.Resource, oh.DevCard
    kind = e['type']
    player = C(e['player']) if e.get('player') else None
    verts = tuple(_vertex_from_json(v) for v in e['vertices']) if 'vertices' in e else None
    simple = {'setupSettlementPlaced': 'placeInitialSettlement', 'settlementBuilt': 'buildSettlement',
              'cityBuilt': 'buildCity'}
    roads = {'setupRoadPlaced': 'placeInitialRoad', 'roadBuilt': 'buildRoad', 'freeRoadPlaced': 'placeFreeRoad'}
    if kind in simple:
        return A(type=simple[kind], player=player, vertex=_vertex_from_json(e['vertex'])), []
    if kind in roads:
        return A(type=roads[kind], player=player, vertices=verts), []
    if kind == 'diceRolled':
        return A(type='rollDice', player=player), [e['die1'], e['die2']]
    if kind == 'robberMoved':
        return A(type='moveRobber', player=player, location=_hex_from_json(e['location'])), []
    if kind == 'resourceStolen':
        return A(type='stealFromPlayer', player=player, target=C(e['target'])), [R(e['resource'])]
    if kind == 'nothingToSteal':
        return A(type='stealFromPlayer', player=player, target=C(e['target'])), []
    if kind == 'turnEnded':
        return A(type='endTurn', player=player), []
    if kind == 'devCardBought':
        return A(type='buyDevCard', player=player), [D(e['card'])]
    if kind == 'knightPlayed':
        loc = _hex_from_json(e['location']) if e.get('location') else None
        return A(type='playKnight', player=player, location=loc), []
    if kind == 'roadBuildingPlayed':
        return A(type='playRoadBuilding', player=player), []
    if kind == 'yearOfPlentyPlayed':
        return A(type='playYearOfPlenty', player=player, resources=[R(r) for r in e['resources']]), []
    if kind == 'monopolyPlayed':
        return A(type='playMonopoly', player=player, resource=R(e['resource'])), []
    if kind == 'bankTradeExecuted':
        return A(type='tradeWithBank', player=player, offering=_resource_map_from_json(e['offering']),
                 requesting=_resource_map_from_json(e['requesting'])), []
    if kind == 'resourcesDiscarded':
        return A(type='discardResources', player=player, resources=_resource_map_from_json(e['resources'])), []
    if kind == 'tradeProposed':
        return A(type='proposeTrade', player=player, offering=_resource_map_from_json(e['offering']),
                 requesting=_resource_map_from_json(e['requesting']), counter_to=e.get('counterTo')), []
    if kind in ('tradeAccepted', 'tradeRejected', 'tradeAnswerWithdrawn'):
        name = {'tradeAccepted': 'acceptTrade', 'tradeRejected': 'rejectTrade',
                'tradeAnswerWithdrawn': 'withdrawTradeAnswer'}[kind]
        return A(type=name, player=player, trade_id=e['tradeId']), []
    if kind == 'tradeCancelled' and e.get('reason') == 'cancelled':
        return A(type='cancelTrade', player=player, trade_id=e['tradeId']), []
    if kind == 'tradeExecuted':
        # an offer is confirmed by its creator naming the partner; a counter-offer by the current player alone
        trade = next((t for t in s.trades if t.trade_id == e['tradeId']), None)
        counter = trade is not None and trade.counter_to is not None
        return A(type='confirmTrade', player=s.current_player, trade_id=e['tradeId'],
                 partner=None if counter else C(e['partner'])), []
    if kind == 'playerLeft':
        return A(type='leaveGame', player=player), []
    raise FoldError(f'no action produces a logged {kind} event here ({e.get("reason", "")})')


def check_invariants(oh, s) -> None:
    for r in oh.Resource:
        total = s.bank.get(r, 0) + sum(p.hand.get(r, 0) for p in s.players)
        if total != 19 or s.bank.get(r, 0) < 0 or any(p.hand.get(r, 0) < 0 for p in s.players):
            raise FoldError(f'{r.value}: bank {s.bank.get(r, 0)} + hands = {total}, not 19')
    from openhex.types import STANDARD_DEV_DECK
    for card, n in STANDARD_DEV_DECK.items():
        held = sum(p.dev_cards.get(card, 0) + p.played_dev_cards.get(card, 0) for p in s.players)
        if s.dev_card_deck.get(card, 0) + held != n:
            raise FoldError(f'{card.value}: deck + held + played != {n}')


def fold(replay: dict, on_action=None, *, keep_turns=None, engine_factory=None):
    """Replay the log in the reference engine. Returns (snapshots, final state); a snapshot is
    (turn number, state JSON before the turn-ending action, colors whose rows are taken). ``on_action(state, action,
    event)``, when given, sees each action and the state it is applied to, before execution (setup rows)."""
    oh = reference()
    from openhex.json_codec import _event_to_json, game_log_from_json, to_json
    config, board, turn_order, _ = game_log_from_json(replay)
    state = oh.GameState.new_game(config, board, turn_order)
    rng = ScriptedRng()
    engine = (engine_factory or oh.OpenHexEngine)(rng=rng)
    events = replay['events']
    snapshots, i = [], 0
    while i < len(events):
        if state.winner is not None:
            raise FoldError(f'{len(events) - i} logged events after the game was won')
        j = i
        while j < len(events) and events[j]['type'] == 'tradeCancelled' and events[j].get('reason') == 'currentPlayerMoved':
            j += 1
        if j == len(events) or events[j]['type'] in DERIVED:
            raise FoldError(f'event {j}: no action precedes {events[min(j, len(events) - 1)]["type"]}')
        action, draws = action_for(oh, events[j], state)
        if on_action is not None:
            on_action(state, action, events[j])
        rng.queue = list(draws)
        result = engine.execute_action(state, action)
        if not result.success:
            raise FoldError(f'event {j} ({events[j]["type"]}): the reference engine refused {action.type}: {result.error}')
        if rng.queue:
            raise FoldError(f'event {j}: logged draws {rng.queue} unused')
        made = [_event_to_json(ev) for ev in result.events]
        logged = events[i:i + len(made)]
        if made != logged:
            raise FoldError(f'event {i}: engine emitted {made[:4]}, the log has {logged[:4]}')
        ended = [ev for ev in made if ev['type'] == 'turnEnded']
        if ended and (keep_turns is None or ended[0]['turnNumber'] in keep_turns):
            before = to_json(state)
            before['trades'] = []       # the turn-ending action closes every standing offer first
            before['pendingAction'] = None
            gone = set(before.get('leftPlayers') or [])
            if action.type == 'leaveGame':
                gone.add(action.player.value)
            snapshots.append((ended[0]['turnNumber'], before, [c.value for c in turn_order if c.value not in gone]))
        state = result.state
        check_invariants(oh, state)
        i += len(made)
    if state.winner is None:
        raise FoldError('the log ends without a winner')
    vp = state.compute_vp(state.winner)
    if vp < config.victory_points:
        raise FoldError(f'winner {state.winner.value} has {vp} VP < {config.victory_points}')
    return snapshots, state


# ------------------------------------------------------------------------------------------------- rows
def static_board(replay: dict) -> dict:
    """``GET /api/games/<id>/board`` from the replay's board (``LocalTable.static_board``)."""
    b = replay['board']
    return {'tiles': [{'hex': t['location'], **{k: v for k, v in t.items() if k != 'location'}} for t in b['tiles']],
            'ports': [{'edge': p['vertices'], **{k: v for k, v in p.items() if k != 'vertices'}} for p in b['ports']],
            'robberHex': b.get('robber')}


def served_world():
    """The served planner's ``_world`` (card-counted world from the view), unbound from its weights."""
    from catan_ai.unified_planner import UnifiedPlanner
    from catan_ai.value_arms_serving import ValueArmPlanner
    if POLICY != 'planner_pv2_tiles_va_t9' or ValueArmPlanner._world is not UnifiedPlanner._world:
        raise RuntimeError('the bridge policy or its world builder changed; re-derive the row pipeline')
    stub = object.__new__(UnifiedPlanner)
    return lambda view: UnifiedPlanner._world(stub, view)


def seat_view(state_json: dict, color: str) -> dict:
    """The seat's ``GET /api/games/<id>/state`` ``state`` (``LocalTable.view``)."""
    from openhex.json_codec import convert_state_field_names, strip_static_board
    filtered = hidden_info().filter_state_for_player(state_json, color)
    strip_static_board(filtered)
    convert_state_field_names(filtered)
    return filtered


def seat_row(state_json: dict, color: str, board: dict, world_of):
    from catan_ai.encoding import encode
    _, obs, ctx = reconstruct(seat_view(state_json, color), color, board, decision='actions')
    return ctx['seat'], encode(obs, world_of(obs))


def game_rows(replay: dict, *, keep_turns=None, engine_factory=None):
    """(rows, stats) for one replay; rows are (turn, seat, color, features, won)."""
    snapshots, final = fold(replay, keep_turns=keep_turns, engine_factory=engine_factory)
    winner = final.winner.value
    bots = {p['color']: p['botId'] for p in replay['players']}
    if bots.get(winner) != replay['winnerBotId']:
        raise FoldError(f'engine winner {winner} is not the logged winner bot {replay["winnerBotId"]}')
    board, world_of = static_board(replay), served_world()
    rows = []
    for turn, state_json, colors in snapshots:
        for color in colors:
            seat, x = seat_row(state_json, color, board, world_of)
            rows.append((turn, seat, color, x, int(color == winner)))
    return rows, {'turns_ended': len(snapshots), 'left_seat_rows_skipped': 4 * len(snapshots) - len(rows),
                  'winner': winner, 'winner_vp': final.compute_vp(final.winner)}


def convert(job):
    index, gid, path = job
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    replay = json.loads(raw)
    try:
        if replay.get('gameId', gid) != gid:
            raise FoldError(f'replay gameId {replay.get("gameId")} != {gid}')
        rows, stats = game_rows(replay)
    except Exception as exc:  # noqa: BLE001 (a game that fails is listed with its reason, never dropped silently)
        return {'index': index, 'id': gid, 'sha256': digest, 'rows': [], 'skip': f'{type(exc).__name__}: {exc}'}
    players = {p['color']: p['botId'] for p in replay['players']}
    names = {p['botId']: p['name'] for p in replay['players']}
    return {'index': index, 'id': gid, 'sha256': digest, 'skip': None, 'stats': stats, 'names': names,
            'rows': [(turn, seat, players[color], x, y) for turn, seat, color, x, y in rows]}


def write_shard(np, out: Path, split: str, number: int, block, results, bot_ids, *, compressed=False):
    from train_value_v2 import file_sha256, shard_stats
    rows = [(r['index'], row) for r in results for row in r['rows']]
    arrays = {'x': np.asarray([row[3] for _, row in rows], dtype=np.float16).reshape(len(rows), -1),
              'y': np.asarray([row[4] for _, row in rows], dtype=np.uint8),
              'game': np.asarray([g for g, _ in rows], dtype=np.int32),
              'leaf': np.full(len(rows), np.nan, dtype=np.float32),
              'shared': np.full(len(rows), np.nan, dtype=np.float32),
              'seat': np.asarray([row[1] for _, row in rows], dtype=np.int8),
              'turn': np.asarray([row[0] for _, row in rows], dtype=np.int16),
              'bot': np.asarray([bot_ids[row[2]] for _, row in rows], dtype=np.int16)}
    if rows and len(rows[0][1]) > 5:  # setup rows (openhex_setup_rows.py) carry their setup round
        arrays['setup_round'] = np.asarray([row[5] for _, row in rows], dtype=np.int8)
    name = out / f'{split}-{number:04d}.npz'
    with name.open('xb') as stream:
        save = np.savez_compressed if compressed else np.savez
        save(stream, **arrays)
    sidecar = {'split': split, 'seeds': list(block), **shard_stats(arrays), 'npz_sha256': file_sha256(name),
               'source_sha256': {str(r['index']): r['sha256'] for r in results},
               'game_ids': {str(r['index']): r['id'] for r in results},
               'skipped_games': {str(r['index']): r['skip'] for r in results if r['skip']}}
    with name.with_suffix('.json').open('x') as stream:
        json.dump(sidecar, stream)
    return sidecar


def run(archive: Path, cfg: dict, out: Path, workers: int = 1, limit_ids=None, log=print, convert_fn=None) -> dict:
    """Convert the declared game set into ``out`` (which must not exist). ``limit_ids`` (tests) converts a given
    id list under a declaration made for it; ``convert_fn`` (default ``convert``) makes one game's rows."""
    import numpy as np
    from artifact_guard import producer_provenance
    import openhex_build  # Codex HOLD @66e1289: verify the pinned reference engine before producing any row
    engine = openhex_build.verify()
    sel = select(archive, cfg)
    if limit_ids is not None:
        sel = {**sel, 'ids': list(limit_ids)}
    check_declaration(cfg, sel)
    out.mkdir(parents=True, exist_ok=False)
    started, provenance = time.monotonic(), producer_provenance()
    index_of = {gid: sel['first_index'] + k for k, gid in enumerate(sel['ids'])}
    jobs = {index_of[g]: (index_of[g], g, str(archive / 'replays' / f'{g}.json')) for g in sel['ids']}
    by_index = {}
    with Pool(workers) as pool:
        for r in pool.imap_unordered(convert_fn or convert, [jobs[k] for k in sorted(jobs)], chunksize=2):
            by_index[r['index']] = r
    bots, rows_by_bot = {}, {}
    for r in by_index.values():
        bots.update(r.get('names') or {})
    bot_ids = {b: k for k, b in enumerate(sorted(bots))}
    for r in by_index.values():
        for row in r['rows']:
            rows_by_bot[row[2]] = rows_by_bot.get(row[2], 0) + 1
    written, rows = {}, {}
    for split, (lo, n) in cfg['split'].items():
        rows[split] = 0
        for start in range(0, n, cfg['shard_games']):
            block = (lo + start, lo + min(start + cfg['shard_games'], n) - 1)
            results = [by_index[k] for k in range(block[0], block[1] + 1)]
            sidecar = write_shard(np, out, split, start // cfg['shard_games'], block, results, bot_ids)
            written[f'{split}-{start // cfg["shard_games"]:04d}'] = sidecar['npz_sha256']
            rows[split] += sidecar['rows']
            log(json.dumps({'split': split, 'block': block, 'rows': sidecar['rows'],
                            'seconds': round(time.monotonic() - started)}))
    skipped = {r['id']: r['skip'] for r in sorted(by_index.values(), key=lambda r: r['index']) if r['skip']}
    done = {'config': cfg, 'shards': written, 'rows': rows, 'games': len(by_index),
            'games_with_rows': sum(1 for r in by_index.values() if r['rows']),
            'skipped_games': skipped, 'excluded_games': sel['excluded'],
            'game_ids_sha256': sel['game_ids_sha256'], 'test_ids_sha256': sel['test_ids_sha256'],
            'left_seat_rows_skipped': sum((r.get('stats') or {}).get('left_seat_rows_skipped', 0) for r in by_index.values()),
            'bots': [[b, bots[b], rows_by_bot.get(b, 0)] for b in sorted(bots)],
            'arrays_sha256': hashlib.sha256(''.join(written[k] for k in sorted(written)).encode()).hexdigest(),
            'seconds': time.monotonic() - started, 'provenance': provenance, 'openhex': engine}
    with (out / 'DONE.json').open('x') as stream:
        json.dump(done, stream, indent=1)
    return done


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--plan', action='store_true', help='print the selection the declaration must record; write nothing')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if args.plan:
        sel = select(args.archive, cfg)
        reasons = {}
        for why in sel['excluded'].values():
            reasons[why] = reasons.get(why, 0) + 1
        print(json.dumps({'games': len(sel['ids']), 'train': len(sel['train']), 'test': len(sel['test']),
                          'split': sel['split'], 'game_ids_sha256': sel['game_ids_sha256'],
                          'test_ids_sha256': sel['test_ids_sha256'], 'excluded': reasons}, indent=1))
        return 0
    if args.out is None:
        parser.error('--out is required unless --plan')
    done = run(args.archive, cfg, args.out, args.workers)
    print(json.dumps({k: done[k] for k in ('games', 'games_with_rows', 'rows', 'skipped_games', 'left_seat_rows_skipped',
                                           'arrays_sha256', 'seconds')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
