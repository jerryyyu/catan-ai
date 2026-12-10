"""Source-pinned economic weights trained against complete-game outcomes."""
import hashlib
import json
import math
import os
from pathlib import Path

from .experiments import source_files
from .numeric import csum
from .planner import (
    _BIT,
    _R_BRICK,
    _R_GRAIN,
    _R_LUMBER,
    _R_ORE,
    _R_WOOL,
    ProductionRobberPlanner,
    _board_planner_info,
)


DEFAULT = [12., .55, 1., 1., .5, 1., 8., 2.]
BOUNDS = [(6., 30.), (.2, 1.2), (.2, 2.), (.1, 3.), (.1, 2.), (.2, 3.), (2., 18.), (.2, 5.)]


SERVED_CHECKPOINT = Path(__file__).resolve().parents[2] / 'checkpoints' / 'planner_parameter.json'


def load_parameters(path=None):
    """Load a source-pinned checkpoint.

    The path is, in order: the argument, ``CATAN_PARAMETER_MODEL``, then the
    served checkpoint committed under ``checkpoints/``. Any mismatch fails closed.
    """
    path = Path(path or os.environ.get('CATAN_PARAMETER_MODEL') or SERVED_CHECKPOINT).resolve()
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get('weights'), list) \
            or not isinstance(data.get('source'), dict) or 'schema' not in data:
        raise ValueError('invalid economic parameter checkpoint structure')
    weights = data['weights']
    if (data['schema'] != 1 or len(weights) != len(BOUNDS)
            or any(type(x) not in (int, float) or not math.isfinite(x) or not lo <= x <= hi
                   for x, (lo, hi) in zip(weights, BOUNDS))):
        raise ValueError('invalid economic parameters')
    # Economic weights do not depend on the opt-in float32 Tiles kernel.
    bound_source = {name: sha for name, sha in data['source'].items() if name != 'tiles_binary'}
    if bound_source != source_files(include_tiles_binary=False):
        raise ValueError('economic parameter source mismatch')
    return weights, hashlib.sha256(raw).hexdigest(), path


class ParameterPlanner(ProductionRobberPlanner):
    def __init__(self, rng):
        super().__init__(rng)
        self.weights, self.model_hash, _ = load_parameters()
        self.load_error = None
        self.purchase_value = self.weights[6]

    def _value(self, game, seat):
        player = game.players[seat]
        if player.points >= 10:
            return 100000.
        w = self.weights
        w7 = w[7]
        income = self._income_readonly(game, seat) if hasattr(self, '_income_readonly') else self._income(game, seat)
        ib, il, iw, ig, io = income[_R_BRICK], income[_R_LUMBER], income[_R_WOOL], income[_R_GRAIN], income[_R_ORE]
        sqrt = math.sqrt
        production = csum((
            1.0 * (ib + w7 * sqrt(ib)),
            1.0 * (il + w7 * sqrt(il)),
            .8 * (iw + w7 * sqrt(iw)),
            1.3 * (ig + w7 * sqrt(ig)),
            1.5 * (io + w7 * sqrt(io)),
        ))  # builtin sum(): compensated since Python 3.12, as the pre-#99 reference
        res = player.resources
        rb, rl, rw, rg, ro = res[_R_BRICK], res[_R_LUMBER], res[_R_WOOL], res[_R_GRAIN], res[_R_ORE]
        hand = csum((
            1.0 * (1.6 * (rb if rb < 3 else 3) + .45 * (rb - 3 if rb > 3 else 0)),
            1.0 * (1.6 * (rl if rl < 3 else 3) + .45 * (rl - 3 if rl > 3 else 0)),
            .8 * (1.6 * (rw if rw < 3 else 3) + .45 * (rw - 3 if rw > 3 else 0)),
            1.3 * (1.6 * (rg if rg < 3 else 3) + .45 * (rg - 3 if rg > 3 else 0)),
            1.5 * (1.6 * (ro if ro < 3 else 3) + .45 * (ro - 3 if ro > 3 else 0)),
        ))  # builtin sum(): compensated since Python 3.12, as the pre-#99 reference
        total_cards = csum((rb, rl, rw, rg, ro))
        discard = .5 * (total_cards - 7 if total_cards > 7 else 0)
        ports = 0.0
        if ib > 5 or il > 5 or iw > 5 or ig > 5 or io > 5:
            pm = _board_planner_info(game.board)[5]
            bmask = 0
            for v in player.settlements:
                bmask |= _BIT[v]
            for v in player.cities:
                bmask |= _BIT[v]
            gen = 3 if (bmask & pm[None]) else 4
            port_terms = []
            if ib > 5:
                port_terms.append((ib - 5) * (4 / (2 if (bmask & pm[_R_BRICK]) else gen) - 1))
            if il > 5:
                port_terms.append((il - 5) * (4 / (2 if (bmask & pm[_R_LUMBER]) else gen) - 1))
            if iw > 5:
                port_terms.append((iw - 5) * (4 / (2 if (bmask & pm[_R_WOOL]) else gen) - 1))
            if ig > 5:
                port_terms.append((ig - 5) * (4 / (2 if (bmask & pm[_R_GRAIN]) else gen) - 1))
            if io > 5:
                port_terms.append((io - 5) * (4 / (2 if (bmask & pm[_R_ORE]) else gen) - 1))
            ports = csum(port_terms)  # builtin csum(): compensated since Python 3.12, as the pre-#99 reference
        development = 0
        for card, _ in player.development:
            development += 6 if card == 'victory_point' else 3
        return (w[0] * player.points + w[1] * production + w[2] * hand - discard
                + w[3] * self._geometry(game, seat) + w[4] * ports + w[5] * development)


def served_status():
    """Return (available, reason) for the checkpoint new games would load."""
    try:
        load_parameters()
    except (KeyError, OSError, ValueError) as exc:
        return False, type(exc).__name__ + ': ' + str(exc)
    return True, None


def compatibility_games(plan):
    """Play a checkpoint's seeded compatibility games and return full traces.

    Each game puts the fitted planner in one seat against ``plan['opponents']``.
    The record shape matches the v13 evaluation binding's trace file, so a
    rebind can be compared with the games the evaluated snapshot played.
    """
    from .bots import make_policy
    from .engine import Game
    from .observation import Observation
    results = []
    for seed in plan['seeds']:
        for focal in plan['seats']:
            names = list(plan['opponents'])
            names.insert(focal, 'planner_parameter')
            game = Game.new([f'{name}-{seat}' for seat, name in enumerate(names)], seed)
            policies = [make_policy(name, seed * 17 + seat + 1) for seat, name in enumerate(names)]
            trace = []
            while game.winner is None and game.turn < plan['max_turns'] and len(trace) < 50000:
                seat = game.current
                action = policies[seat].choose(Observation.for_policy(game, seat, policies[seat]), seat)
                game.apply(seat, action)
                trace.append({'seat': seat, 'action': action})
            results.append({'seed': seed, 'seat': focal, 'winner': game.winner, 'turn': game.turn,
                            'points': [p.points for p in game.players], 'trace': trace,
                            'final_rng': repr(game.rng.getstate())})
    return results


def trace_digest(games):
    return hashlib.sha256(json.dumps(games, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def compatibility_digest(plan):
    return trace_digest(compatibility_games(plan))
