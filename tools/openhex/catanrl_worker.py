"""Line-oriented worker executed in catanrl's own pinned Python environment."""

from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import fields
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


@contextmanager
def reuse_graph_topology(sparse=None):
    """Compute the graph once when every row has identical topology inputs."""
    import torch
    from catanrl.models import graph

    full_topology = graph.topology

    def shared_topology(rows, valid):
        size = len(rows.nodes)
        parts = (rows.nodes[..., valid['nodes']], rows.tiles[..., valid['tiles']],
                 rows.edges[..., valid['edges']], rows.edge_nodes, rows.tile_nodes)
        if size <= 1 or not all(torch.equal(x, x[:1].expand_as(x)) for x in parts):
            return full_topology(rows, valid)
        first = type(rows)(*(getattr(rows, attr.name)[:1] for attr in fields(rows)))
        topology = full_topology(first, valid)
        tensors = (getattr(topology, attr.name) for attr in fields(topology))
        expanded = type(topology)(*(x.expand(size, *x.shape[1:]) for x in tensors))
        if sparse is not None:
            sparse.register(topology, expanded)
        return expanded

    # The worker handles one request at a time and owns its model. Leave the
    # policy head and all other call sites on the original implementation.
    graph.topology = shared_topology
    try:
        with sparse.forward() if sparse is not None else nullcontext():
            yield
    finally:
        graph.topology = full_topology


def value_only_judge(native, *, tight_batch=False, shared_topology=False, sparse=None, residual=None):
    import numpy as np
    import torch
    from catanrl.bridge.trading import TradeJudge
    from catanrl.search.evaluator import BatchEvaluator

    class Critic(BatchEvaluator):
        def bucket(self, rows):
            return rows if tight_batch else super().bucket(rows)

        def _forward(self, obs, state=None):
            model = self.model
            rows = model.backbone.reader(obs)
            with (reuse_graph_topology(sparse) if shared_topology else nullcontext(),
                  residual.forward() if residual is not None else nullcontext()):
                features = model.backbone(obs, rows)
            present = model._present(rows)
            values = torch.sigmoid(model.value_head(features, present)) * present
            return values.new_empty((len(obs), 0)), values

    class Judge(TradeJudge):
        def _values(self, rows):
            model = self.native.model
            if self._critic_model is not model:
                if not model.shared or model.recurrent:
                    raise ValueError('value-only trade batching requires the pinned shared stateless model')
                self._critic = Critic(model, device=self.device, infer_rows=self.infer_rows, mode='fast')
                self._critic.num_actions = 0
                self._critic_model = model
            self.stats['critic_rows'] += len(rows)
            return np.asarray(self._critic(rows)[1], dtype=np.float64)

    return Judge(native, device='cpu')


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


def load_kernel(path, module_name, class_name):
    filename = Path(__file__).with_name(f'{module_name}.py')
    spec = importlib.util.spec_from_file_location(module_name, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, class_name)(Path(path))


def main(spec, expected_core=None, variant=None, overlay=None, graph_kernel=None, residual_kernel=None):
    if overlay:
        root = Path(overlay).resolve()
        sys.path[:0] = [str(root / 'native'), str(root / 'upstream')]
    if expected_core:
        check_compatibility(expected_core)
    if overlay:
        check_v2_rules()
    import torch
    from catanrl.bridge import openhex
    from catanrl.bridge.trading import TradeJudge

    if overlay and Path(openhex.__file__).resolve() != root / 'upstream/catanrl/bridge/openhex.py':
        raise RuntimeError('CatanRL imported an unexpected OpenHex bridge')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    native, label = openhex.native_for(spec, device='cpu')
    sparse = load_kernel(graph_kernel, 'catanrl_native_graph', 'SparseAggregation') if graph_kernel else None
    residual = load_kernel(residual_kernel, 'catanrl_residual', 'FusedResidual') if residual_kernel else None
    shared_topology = sparse is not None or variant == 'openhex-v2-shared-topology'
    tight_batch = shared_topology or variant in ('openhex-v1-tight-batch', 'openhex-v2-tight-batch')
    value_only = tight_batch or variant == 'openhex-v1-value-only'
    judge = (value_only_judge(native, tight_batch=tight_batch, shared_topology=shared_topology,
                             sparse=sparse, residual=residual)
             if value_only else TradeJudge(native, device='cpu'))
    seats, clocks = {}, {}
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
                result = None
            elif op == 'step':
                key = cmd['id']
                started = perf_counter()
                now = clocks.setdefault(key, 0)
                if key not in seats:
                    seats[key] = openhex.OpenHexSeat(native, key, cmd['state'], cmd['color'], judge=judge)
                seat = seats[key]
                for action, events in cmd['sent']:
                    seat.sent(action, {'events': events})
                seat.feed(cmd['events'])
                if seat.over:
                    raise RuntimeError('the upstream replay reports a winner while OpenHex is active')
                try:
                    plan = seat.plan(cmd['state'])
                except (openhex.OpenHexError, ValueError, RuntimeError):
                    # Match the released hosted daemon's fallback for a planning failure.
                    plan = openhex.Plan(seat.fallback(cmd['state']))
                actions = plan.actions if plan else []
                if actions:
                    seat.check(cmd['state'])
                else:
                    clocks[key] += 1
                result = {'actions': actions, 'upstream_ms': (perf_counter() - started) * 1000,
                          'native_fallbacks': seat.fallbacks,
                          'replay_mismatches': seat.stats.get('mismatches', 0)}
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
