"""P1-encoded setup-settlement rows from the public OpenHex 4-player replays (experiments/openhex-setup-rows-v1.json).

Same archive, selection, split, game indices and fold as ``openhex_replay_rows.py`` (openhex-rows-v1): every replay
is re-executed by the pinned reference engine with every emitted event checked against the log, so a game that
converts there converts here and the two roots share their held-out games.

Rows. Before each ``placeInitialSettlement`` the reference state is serialized and, for the placing seat, put through
the server's view code and the bridge's ``reconstruct`` (decision ``setup_settlement``): the exact observation the
served ``planner_pv2_tiles_va_p1_oh_et`` receives on the ladder. ``value_arms_serving.setup_afterstates`` then builds
the encoder-v2 afterstate of every legal vertex with the served world builder, the very rows the P1 net scores when
it places. The row of the vertex the seat actually played is kept (the logged vertex must be legal there); label =
the seat's bot won the game. That is P1's setup-root convention (experiments/setup-v2-*.json: after each of the 8
setup settlements, the placing seat's afterstate, label = that seat won). Unchosen candidates have no outcome and
are not rows; their count is kept (``legal``). A seat that leaves during setup keeps the rows it placed (label 0, as
openhex-rows-v1 keeps a leaver's rows until it leaves), so such a game has fewer than 8 rows (``setup_rows`` stats).

Output: ``reencode_v2.py``'s shard format through ``openhex_replay_rows.write_shard`` (``turn`` holds the setup
decision index 0..7, ``seat`` the engine seat, ``bot`` the bot id, ``setup_round`` OpenHex's ``setupRound`` 1/2), sidecars with every replay's SHA-256, ``DONE.json``.

    openhex_setup_rows.py --archive <archive> --config experiments/openhex-setup-rows-v1.json --out runs/openhex-setup-rows-v1
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import openhex_replay_rows as ohr  # noqa: E402
from openhex_replay_rows import FoldError  # noqa: E402

SETUP_DECISIONS = 8
SIBLING = ROOT / 'experiments' / 'openhex-rows-v1.json'


def check_same_games(cfg: dict, sibling: dict | None = None) -> None:
    """The setup root must select, split and index exactly the games openhex-rows-v1 does."""
    sib = sibling if sibling is not None else json.loads(SIBLING.read_text())
    keys = ('games', 'game_ids_sha256', 'test_ids_sha256')
    if (cfg['openhex'] != sib['openhex'] or cfg['split'] != sib['split']
            or [{k: r[k] for k in keys} for r in cfg['roots']] != [{k: r[k] for k in keys} for r in sib['roots']]):
        raise ValueError('the setup declaration does not select, split and index the openhex-rows-v1 games')


def served_setup_bot():
    """A stand-in carrying the served placement path's world builder (``setup_afterstates`` reads ``bot._world``)."""
    from catan_ai.openhex_tuned import OpenHexTunedP1Planner
    from catan_ai.unified_planner import UnifiedPlanner
    from catan_ai.value_arms_serving import PlacementValuePlanner
    if (PlacementValuePlanner not in OpenHexTunedP1Planner.__mro__
            or OpenHexTunedP1Planner._world is not UnifiedPlanner._world):
        raise RuntimeError('the served placement path or its world builder changed; re-derive the setup rows')
    return SimpleNamespace(_world=ohr.served_world())


def setup_snapshots(replay: dict):
    """(snapshots, final state); a snapshot is (decision index, state JSON before the placement, color, vertex JSON,
    setup round 1/2 from the reference state's ``setupRound``, checked against the placement order)."""
    snaps, rounds = [], []

    def before(state, action, event):
        if action.type == 'placeInitialSettlement':
            from openhex.json_codec import to_json  # importable once fold has loaded the pinned reference
            snaps.append((len(snaps), to_json(state), action.player.value, event['vertex']))
            rounds.append(int(state.setup_round))

    _, final = ohr.fold(replay, on_action=before)
    colors = [c for _, _, c, _ in snaps]
    if not 0 < len(snaps) <= SETUP_DECISIONS or any(colors.count(c) > 2 for c in colors):
        raise FoldError(f'{len(snaps)} setup settlements ({colors})')
    by_index = [1 + (k >= 4) for k in range(len(snaps))]
    by_count = [1 + colors[:k].count(c) for k, c in enumerate(colors)]
    if rounds != by_count or (len(snaps) == SETUP_DECISIONS and rounds != by_index):
        raise FoldError(f'OpenHex setupRound {rounds} disagrees with the placement order')
    return [(*snap, r) for snap, r in zip(snaps, rounds)], final


def setup_row(state_json: dict, color: str, vertex: dict, board: dict, bot):
    """(engine seat, chosen afterstate features, number of legal vertices, chosen candidate index)."""
    from catan_ai.value_arms_serving import setup_afterstates
    from tools.openhex.board import cube
    from tools.openhex.state import reconstruct
    _, obs, ctx = reconstruct(ohr.seat_view(state_json, color), color, board, decision='setup_settlement')
    if obs.phase != 'setup_settlement':
        raise FoldError(f'reconstructed phase {obs.phase}')
    seat = ctx['seat']
    legal, rows = setup_afterstates(bot, obs, seat)
    played = ctx['board_map'].vertex_to_engine[cube(vertex)]
    hit = [k for k, a in enumerate(legal) if a.get('vertex') == played]
    if len(hit) != 1:
        raise FoldError(f'logged setup vertex {played} is not one legal candidate here')
    return seat, rows[hit[0]], len(legal), hit[0]


def game_rows(replay: dict):
    """(rows, stats); rows are (decision index, seat, color, features, won)."""
    snaps, final = setup_snapshots(replay)
    winner = final.winner.value
    bots = {p['color']: p['botId'] for p in replay['players']}
    if bots.get(winner) != replay['winnerBotId']:
        raise FoldError(f'engine winner {winner} is not the logged winner bot {replay["winnerBotId"]}')
    board, bot = ohr.static_board(replay), served_setup_bot()
    rows, legal = [], []
    for k, state_json, color, vertex, rnd in snaps:
        seat, x, n, _ = setup_row(state_json, color, vertex, board, bot)
        rows.append((k, seat, color, x, int(color == winner), rnd))
        legal.append(n)
    if sum(r[4] for r in rows) != 2:
        raise FoldError('the winner does not own exactly two setup rows')
    return rows, {'legal': legal, 'setup_rows': len(rows), 'left_seat_rows_skipped': SETUP_DECISIONS - len(rows),
                  'winner': winner}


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
            'rows': [(k, seat, players[color], x, y, r) for k, seat, color, x, y, r in rows]}


def run(archive: Path, cfg: dict, out: Path, workers: int = 1, limit_ids=None, log=print) -> dict:
    if limit_ids is None:
        check_same_games(cfg)
    return ohr.run(archive, cfg, out, workers, limit_ids=limit_ids, log=log, convert_fn=convert)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    done = run(args.archive, cfg, args.out, args.workers)
    print(json.dumps({k: done[k] for k in ('games', 'games_with_rows', 'rows', 'skipped_games', 'arrays_sha256',
                                           'seconds')}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
