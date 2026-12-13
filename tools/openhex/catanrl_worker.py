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


def load_kernel(path, module_name, class_name):
    filename = Path(__file__).with_name(f'{module_name}.py')
    spec = importlib.util.spec_from_file_location(module_name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)(Path(path))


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
    seats, clocks, aside, fallbacks = {}, {}, {}, {}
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
                result = None
            elif op == 'step':
                key = cmd['id']
                started = perf_counter()
                now = clocks.setdefault(key, 0)
                if key not in seats:
                    seats[key] = openhex.OpenHexSeat(native, key, cmd['state'], cmd['color'], judge=judge)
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
                    # its discard) has no plan, so the seat plays the released daemon's planning-failure
                    # fallback (seed 16132614, crl-arm of devcard-d12-dev-v2).
                    actions = seat.fallback(cmd['state']) if awaits(cmd['state'], cmd['color']) else []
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
        except Exception as exc:  # serialise failures without inventing a fallback
            reply = {'error': f'{type(exc).__name__}: {exc}'}
        wire.write(json.dumps(reply) + '\n')
        wire.flush()


if __name__ == '__main__':
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        main(*sys.argv[1:])
