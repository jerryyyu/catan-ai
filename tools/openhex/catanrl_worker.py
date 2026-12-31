"""Line-oriented worker executed in catanrl's own pinned Python environment."""

from contextlib import redirect_stdout
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace


def check_compatibility(expected_core):
    from cppanatron import Action, ActionType, Game, MapType, PlayerSetup, _core

    if Path(_core.__file__).resolve() != Path(expected_core).resolve():
        raise RuntimeError('catanrl imported an unexpected native extension')
    game = Game(2, map_type=MapType.TOURNAMENT, seed=3)
    game.apply_setup([
        PlayerSetup(settlements=[1], roads=[(1, 6), (6, 7), (7, 8), (8, 9)], resources=(1, 1, 0, 0, 0)),
        PlayerSetup(settlements=[10]),
    ], current_player=0, has_rolled=True)
    color = game.colors[0]
    game.execute(Action(color, ActionType.BUILD_ROAD, (9, 10)))
    if game.board.longest_road(color) != 5 or game.board.longest_road_color != color:
        raise RuntimeError('native engine failed the OpenHex road endpoint fixture')


def load_local_critic(path, expected_sha256):
    source = Path(path).read_bytes()
    if sha256(source).hexdigest() != expected_sha256:
        raise ValueError('local CatanRL critic changed before worker start')
    namespace = {}
    exec(compile(source, path, 'exec'), namespace)
    return namespace['value_only_judge']


def check_v2_rules():
    from cppanatron import Action, ActionType, Game, HandTracker, MapType, PlayerSetup

    game = Game(2, map_type=MapType.TOURNAMENT, seed=3)
    game.apply_setup([
        PlayerSetup(settlements=[7], roads=[(6, 7), (7, 8), (8, 9)], resources=(2, 2, 0, 0, 0)),
        PlayerSetup(settlements=[1, 10]),
    ], current_player=0, has_rolled=True)
    color = game.colors[0]
    for edge in ((1, 6), (9, 10)):
        game.execute(Action(color, ActionType.BUILD_ROAD, edge))
    if game.board.longest_road(color) != 5 or game.board.longest_road_color != color:
        raise RuntimeError('native engine failed the two blocked endpoints fixture')

    game = Game(2, map_type=MapType.TOURNAMENT, vps_to_win=4, seed=3)
    game.apply_setup([
        PlayerSetup(settlements=[7]),
        PlayerSetup(cities=[1, 10]),
    ], current_player=0, has_rolled=True)
    if game.winning_color is not None or not HandTracker(game, 0).consistent_with(game):
        raise RuntimeError('native engine failed the off-turn victory and tracker fixture')
    game.execute(Action(game.colors[0], ActionType.END_TURN))
    if game.winning_color != game.colors[1]:
        raise RuntimeError('native engine failed the active-turn victory fixture')


def placeholder_winner(seat, victory_point_card):
    """The color whose upstream replay win rests on placeholder victory point cards, else None.

    OpenHex checks victory for the current player only, so another seat may hold ten points
    off-turn (a Longest Road award moved by someone else's build) until its own turn. The
    upstream replay re-deals placeholder victory point cards on the assumption that no seat
    holds a winning count, which can hand that seat's card to the current player and make
    it win the replay (seed 16131581, crl-ctl of devcard-d2-dev-v1). Only another seat's win
    without a gameWon event, at fewer public points than the target, matches that case.
    """
    game = seat.replay.game
    winner = game.winning_color
    if seat.log.won is not None or winner is None:
        return None
    index = seat.colors.index(winner.name)
    player = game.player(index)
    public, cards = player.victory_points, player.development_cards[victory_point_card]
    if index == seat.seat or public >= game.vps_to_win or public + cards < game.vps_to_win:
        return None
    return winner.name


def awaits(state, color):
    """Whether OpenHex waits on ``color``: its discard, or any other pending move of its turn."""
    pending = state.get('pendingAction') or {}
    if pending.get('type') == 'discardResources':
        return color in (pending.get('players') or {})
    return state.get('currentPlayer') == color


RESOURCES = ('wood', 'brick', 'sheep', 'wheat', 'ore')


def hex_vertices(h):
    """OpenHex's six vertices of a hex (types.HexPoint.vertices), as coordinate tuples."""
    x, y, z = h['x'], h['y'], h['z']
    return {(x + 1, y, z + 1), (x + 1, y, z), (x + 1, y + 1, z), (x, y + 1, z), (x, y + 1, z + 1), (x, y, z + 1)}


def mandatory_move(state, color, tiles):
    """The move OpenHex awaits from ``color`` that needs no plan, from the seat-visible state only.

    A stood-aside seat's replay is frozen at its placeholder win, so nothing here reads it:
    roll, end the turn after the roll, discard the most-held cards of the seat's own hand,
    move the robber to the first tile (board order) without our buildings, and steal from
    the first listed target. ``tiles`` is the static board from the seat's first state. Any
    other awaited transition is refused before anything is submitted.
    """
    pending = state.get('pendingAction') or {}
    kind = pending.get('type')
    if kind == 'discardResources':
        owed = (pending.get('players') or {}).get(color)
        hand = dict(next(p for p in state['players'] if p['color'] == color).get('hand') or {})
        if not isinstance(owed, int) or owed <= 0 or sum(hand.values()) < owed:
            raise RuntimeError(f'unsupported placeholder transition: discard {owed!r} from {hand!r}')
        picked = {}
        for _ in range(owed):
            resource = max((r for r in RESOURCES if hand.get(r, 0) > 0), key=lambda r: hand[r])
            picked[resource] = picked.get(resource, 0) + 1
            hand[resource] -= 1
        return [{'type': 'discardResources', 'resources': picked}]
    if state.get('currentPlayer') != color or state.get('isSetupPhase') or state.get('winner'):
        raise RuntimeError(f'unsupported placeholder transition: {kind!r} awaited outside our main turn')
    if kind == 'rollDice':
        return [{'type': 'rollDice'}]
    if kind is None and state.get('dice'):
        return [{'type': 'endTurn'}]
    if kind == 'moveRobber' and (state.get('config') or {}).get('robberMode') == 'normal':
        board = state.get('board') or {}
        robber = board.get('robberHex')
        ours = {tuple(b['vertex'][k] for k in 'xyz') for kind_ in ('settlements', 'cities')
                for b in board.get(kind_) or [] if b['player'] == color}
        legal = [t['hex'] for t in tiles if t['hex'] != robber]
        clear = [h for h in legal if not hex_vertices(h) & ours]
        if clear or legal:
            return [{'type': 'moveRobber', 'location': (clear or legal)[0]}]
    if kind == 'stealFromPlayer' and pending.get('targets'):
        return [{'type': 'stealFromPlayer', 'target': pending['targets'][0]}]
    raise RuntimeError(f'unsupported placeholder transition: {kind!r} awaited')


def load_kernel(path, module_name, class_name):
    filename = Path(__file__).with_name(f'{module_name}.py')
    spec = importlib.util.spec_from_file_location(module_name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)(Path(path))


#: Variants whose trade critic shares one board topology across a batch (``share_exact_topology``).
SHARED_TOPOLOGY_VARIANTS = ('openhex-v2-tight-batch',)
#: Topology fields that are pure functions of ``edge_nodes`` / ``tile_nodes`` (the rest read ``valid`` features).
BOARD_FIELDS = ('node_from_node', 'node_from_edge', 'node_from_tile', 'tile_from_node', 'edge_from_node', 'edge_ends')


def share_exact_topology(graph):
    """Compute ``graph.topology`` once per batch whose rows share one board, bit-identically.

    A trade critic batch is one game's board under different hands, so every row has the
    same ``edge_nodes`` and ``tile_nodes``. The upstream topology of a row reads only that
    row, and every step is exact in float32: one-hot equalities, ``bmm`` sums of at most a
    few 0/1 terms, sums of small integers and correctly rounded divisions. Row 0's
    adjacency is therefore bitwise the adjacency of every row. The shared fields are
    materialized with the strides the full computation produces (taken from a two-row
    run), so every later kernel sees the same values in the same layout. The ``valid``
    fields are per-row reads, taken from the full rows as upstream does. A batch with one
    row, differing boards or an unexpected layout takes the upstream function unchanged.
    Decisions are unchanged: the parity test pins full action traces (tests/test_openhex_catanrl_speed.py).
    """
    import dataclasses

    import torch

    full = graph.topology

    def topology(rows, valid):
        size = rows.edge_nodes.shape[0]
        if size < 3 or not (torch.equal(rows.edge_nodes, rows.edge_nodes[:1].expand_as(rows.edge_nodes))
                            and torch.equal(rows.tile_nodes, rows.tile_nodes[:1].expand_as(rows.tile_nodes))):
            return full(rows, valid)
        pair = full(type(rows)(**{f.name: getattr(rows, f.name)[:2] for f in dataclasses.fields(rows)}), valid)
        shared = {}
        for name in BOARD_FIELDS:
            x = getattr(pair, name)
            if x.stride(0) != x[0].numel():  # the batch must be the outermost dense dimension
                return full(rows, valid)
            out = torch.empty_strided((size, *x.shape[1:]), x.stride(), dtype=x.dtype, device=x.device)
            shared[name] = out.copy_(x[:1].expand_as(out))
        return graph.Topology(
            node_valid=rows.nodes[..., valid['nodes']].unsqueeze(-1),
            tile_valid=rows.tiles[..., valid['tiles']].unsqueeze(-1),
            edge_valid=rows.edges[..., valid['edges']].unsqueeze(-1),
            **shared,
        )

    topology.upstream = full
    graph.topology = topology
    return topology


def main(spec, expected_core=None, variant=None, overlay=None, local_critic=None, critic_sha256=None,
         graph_kernel=None, residual_kernel=None):
    if overlay:
        root = Path(overlay).resolve()
        sys.path[:0] = [str(root / 'native'), str(root / 'upstream')]
    if expected_core:
        check_compatibility(expected_core)
    if overlay:
        check_v2_rules()
    import torch
    from catanrl.bridge import openhex
    from catanrl.bridge.position import VICTORY_POINT
    from catanrl.bridge.trading import TradeJudge

    if overlay and Path(openhex.__file__).resolve() != root / 'upstream/catanrl/bridge/openhex.py':
        raise RuntimeError('CatanRL imported an unexpected OpenHex bridge')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    native, label = openhex.native_for(spec, device='cpu')
    if local_critic is None:
        judge = TradeJudge(native, device='cpu')
    else:
        factory = load_local_critic(local_critic, critic_sha256)
        sparse = load_kernel(graph_kernel, 'catanrl_native_graph', 'SparseAggregation') if graph_kernel else None
        residual = load_kernel(residual_kernel, 'catanrl_residual', 'FusedResidual') if residual_kernel else None
        shared = sparse is not None or variant == 'openhex-v2-shared-topology'
        if shared:
            judge = factory(native, tight_batch=True, shared_topology=True, sparse=sparse, residual=residual)
        else:
            judge = factory(native, tight_batch=variant in ('openhex-v1-tight-batch', 'openhex-v2-tight-batch'))
        if variant in SHARED_TOPOLOGY_VARIANTS:
            from catanrl.models import graph

            share_exact_topology(graph)
    seats, clocks, aside, fallbacks, tiles = {}, {}, {}, {}, {}
    now = 0
    # One virtual second per poll matches the upstream daemon's default poll interval.
    # No wall-clock jitter influences trading, and no real sleeps enter the arena.
    openhex.time = SimpleNamespace(monotonic=lambda: now)

    for line in sys.stdin:
        try:
            cmd = json.loads(line)
            op = cmd['op']
            if op == 'probe':
                result = label
            elif op == 'close':
                seats.pop(cmd['id']).close()
                clocks.pop(cmd['id'])
                aside.pop(cmd['id'], None)
                fallbacks.pop(cmd['id'], None)
                tiles.pop(cmd['id'], None)
                result = None
            elif op == 'step':
                key = cmd['id']
                started = perf_counter()
                now = clocks.setdefault(key, 0)
                if key not in seats:
                    seats[key] = openhex.OpenHexSeat(native, key, cmd['state'], cmd['color'], judge=judge)
                    tiles[key] = (cmd['state'].get('board') or {}).get('tiles') or []
                seat = seats[key]
                if key not in aside:
                    for action, events in cmd['sent']:
                        seat.sent(action, {'events': events})
                    seat.feed(cmd['events'])
                    if seat.over:
                        winner = placeholder_winner(seat, VICTORY_POINT)
                        if winner is None:
                            raise RuntimeError('the upstream replay reports a winner while OpenHex is active')
                        aside[key] = winner
                if key in aside:
                    # The replay has ended on a placeholder win, and OpenHex ends the game at the off-turn
                    # holder's turn. Like the released daemon (plan() is None once over), the seat stands
                    # aside meanwhile: no game waits on its answers. A move OpenHex waits on (its turn or
                    # its discard; seed 16132614, crl-arm of devcard-d12-dev-v2) has no plan, and the
                    # daemon's fallback reads the frozen replay, so the seat plays mandatory_move.
                    awaited = awaits(cmd['state'], cmd['color'])
                    actions = mandatory_move(cmd['state'], cmd['color'], tiles[key]) if awaited else []
                    if actions:
                        fallbacks[key] = fallbacks.get(key, 0) + 1
                else:
                    try:
                        plan = seat.plan(cmd['state'])
                    except (openhex.OpenHexError, ValueError, RuntimeError):
                        # Match the released hosted daemon's fallback for a planning failure.
                        plan = openhex.Plan(seat.fallback(cmd['state']))
                    actions = plan.actions if plan else []
                if actions and key not in aside:  # an over replay is no longer fed, so it is not compared
                    seat.check(cmd['state'])
                elif not actions:
                    clocks[key] += 1
                result = {'actions': actions, 'upstream_ms': (perf_counter() - started) * 1000,
                          'native_fallbacks': seat.fallbacks,
                          'replay_mismatches': seat.stats.get('mismatches', 0)}
                if key in aside:
                    result['placeholder_winner'] = aside[key]
                    result['placeholder_fallbacks'] = fallbacks.get(key, 0)
            else:
                raise ValueError(f'unknown operation {op!r}')
            reply = {'result': result}
        except Exception as exc:  # noqa: BLE001  serialise failures without inventing a fallback
            reply = {'error': f'{type(exc).__name__}: {exc}'}
        wire.write(json.dumps(reply) + '\n')
        wire.flush()


if __name__ == '__main__':
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        main(*sys.argv[1:])
