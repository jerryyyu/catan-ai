"""DEV candidates from experiments/value-arms.json: ``planner_pv2_tiles_va_<arm>``.

Each candidate is ``planner_pv2_tiles_buyfix`` (served PV search with the red-team purchase-scoring fixes, PR #59;
bundled per the owner's decision, board #1 comment 6756308802) with its value transformer replaced by the
value-arms checkpoint ``<arm>``, exported for NumPy serving (``scripts/export_tiles_npz.py``). Each export is
pinned to the .pt SHA-256 that ``scripts/value_arms_gate.py`` scored. Weights are local artifacts
(``checkpoints/value_tiles_va_<arm>.npz``); only the meta files are committed.
"""
from pathlib import Path

from .purchase_scoring import PVSearchTilesBuyFixPlanner
from .unified_planner import AcceptanceOfferPlanner

CHECKPOINTS = Path(__file__).resolve().parents[2] / 'checkpoints'
# arm -> the .pt SHA-256 the offline gate scored (runs/value-arms-v1/<arm>-gate.json on ultra)
ARMS = {
    't9': 'db4bc28e01b37dd74f963ff3b8cddd7789a0f22e8ace1a0bc73f99541cc60c12',
    't8': 'ad8038358820e66d022dedf4b27a28b4bd450d2cf4f2c3aae23cbb424a4d622a',
    's1': '3096f12ec645ccbda8359c45ad95ffc29e9b71853fddfed7fa0eb5178a5d3101',  # offline FAIL; screened by owner decision
}
# placement-value arms (experiments/placement-value.json): the .pt sha the placement gate scored
PLACEMENT_ARMS = {'p1': '95571cf567db6cc74a13fe790bd7372e748fa3b8e4f76fc8181a8368d4ecc4b0'}
# T12 value arms promoted to release (experiments/value-t12.json, t12-self-screen-t12s.json): the .pt sha the T12 DEV
# self-screen pinned. Only ``openhex_tuned.OpenHexTunedP1T12sPlanner`` (served P1+E+T+t12s, release row 12) loads it.
T12_ARMS = {'t12s': '570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e'}
# Release pins: the npz SHA-256 of each export a release approved (served T9, release row 9; served P1, row 10; t12s,
# the value net of the served P1+E+T+t12s, row 12: byte-identical to its DEV export ``value_tiles_dev_t12s``). The .pt
# label is declared by the export's own metadata, so a self-consistent export of other weights carrying that label
# passes the checks above; this pin binds the arm to the approved bytes (Codex HOLD on PR #110 @6ebc4f5). Used by both
# bot construction here and the served-availability check in api.py.
RELEASE_NPZ = {
    't9': 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5',
    'p1': '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655',
    't12s': 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e',
}
EXPLORE_END_TURN_RATE = 0.05  # experiments/value-data-t10.json


def check_release(net, arm):
    """Raise unless ``net`` (already SHA-verified against its metadata) is the released export of ``arm``."""
    pin = RELEASE_NPZ.get(arm)
    if pin is not None and net.meta.get('npz_sha256') != pin:
        raise ValueError(f'value_tiles_va_{arm}: npz {net.meta.get("npz_sha256")} is not the released export {pin}')


class ValueArmPlanner(PVSearchTilesBuyFixPlanner):
    """``planner_pv2_tiles_buyfix`` scored by one value-arms checkpoint."""

    ARM = None

    def __init__(self, rng=None):
        from .tiles_value import load_tiles_value_net
        AcceptanceOfferPlanner.__init__(self, rng)
        net = load_tiles_value_net(CHECKPOINTS / f'value_tiles_va_{self.ARM}')
        if net.meta.get('pt_sha256') != ARMS[self.ARM] or net.meta.get('value_arm') != self.ARM:
            raise ValueError(f'value_tiles_va_{self.ARM}: exported from {net.meta.get("pt_sha256")}, '
                             f'the gate scored {ARMS[self.ARM]}')
        check_release(net, self.ARM)
        self.net = net


def _load_pinned(stem, pins, arm):
    from .tiles_value import load_tiles_value_net
    net = load_tiles_value_net(CHECKPOINTS / f'value_tiles_va_{stem}')
    if net.meta.get('pt_sha256') != pins[arm] or net.meta.get('value_arm') != arm:
        raise ValueError(f'value_tiles_va_{stem}: exported from {net.meta.get("pt_sha256")}, the gate scored {pins[arm]}')
    check_release(net, arm)
    return net


class PlacementValuePlanner(ValueArmPlanner):
    """``planner_pv2_tiles_va_p1``: the T9 candidate (served) with its two setup settlements chosen by the P1 value net
    (experiments/placement-value.json, offline PASS) over the afterstate of each legal vertex, instead of the fitted
    economic score. Everything else, including the actions-phase value net (T9), is the served bot's, so a screen of
    this policy measures placement alone. Setup has no hidden hands, so the chooser's world is exact."""

    ARM = 't9'

    def __init__(self, rng=None):
        super().__init__(rng)
        self.setup_net = _load_pinned('p1', PLACEMENT_ARMS, 'p1')

    def choose(self, view, seat):
        if view.phase != 'setup_settlement':
            return super().choose(view, seat)
        legal, rows = setup_afterstates(self, view, seat)
        logits = [float(v) for v in self.setup_net.logits(rows)]
        return legal[max(range(len(legal)), key=logits.__getitem__)]


def setup_afterstates(bot, view, seat):
    """(legal settlement actions, encoder-v2 rows of the position after each) from the chooser's view.

    The public projection leaves the setup counters at their defaults, and the engine grants a second settlement's
    starting hand only when ``setup_index >= 4``; the counters are copied from the view so the rows equal the
    real engine's afterstates, which the P1 net was trained and gated on (Codex HOLD @3da1ce2; opening.py precedent).
    """
    from copy import deepcopy
    from .encoding import encode
    from .observation import Observation
    legal = view.legal_actions(seat)
    world = bot._world(view)
    world.setup_index = view.setup_index
    world.pending_setup_vertex = view.pending_setup_vertex
    rows = []
    for action in legal:
        child = deepcopy(world, {id(world.board): world.board})
        child.apply(seat, action)
        rows.append(encode(Observation.from_game(child, seat, include_events=False), child))
    return legal, rows


class ExploreEndTurnPlanner(ValueArmPlanner):
    """``planner_pv2_tiles_va_t9_explore``: the served T9 for data generation (experiments/value-data-t10.json) that,
    with probability ``EXPLORE_END_TURN_RATE`` at each actions-phase decision where ending the turn and a city or
    settlement build are both legal, ends the turn through the served end-of-turn path instead. The draw uses the
    policy's own seeded rng, so a replay from the game seed reproduces it. It gives the value data the "end now with a
    buildable hand" rows the recipe review found missing (board #1 comment 6771511862)."""

    ARM = 't9'
    BUILDS = ('build_city', 'build_settlement')

    def __init__(self, rng=None):
        super().__init__(rng)
        self.explored = 0

    def choose(self, view, seat):
        if view.phase == 'actions':
            legal = view.legal_actions(seat)
            # rate 0 makes no draw, so a zero-rate wrapper is its base policy draw for draw (T14 test)
            if (any(a['type'] == 'end_turn' for a in legal) and any(a['type'] in self.BUILDS for a in legal)
                    and EXPLORE_END_TURN_RATE > 0 and self.rng.random() < EXPLORE_END_TURN_RATE):
                self.explored += 1
                action = (self._fallback(view, seat) if any(a['type'] == 'play_development' for a in legal)
                          else {'type': 'end_turn'})
                return self._end_of_turn_offer(view, seat, action)
        return super().choose(view, seat)


class ExploreP1Planner(ExploreEndTurnPlanner, PlacementValuePlanner):
    """``planner_pv2_tiles_va_p1_explore``: P1 (``planner_pv2_tiles_va_p1``: T9 play, setup settlements by the P1 net)
    with the same seeded ``EXPLORE_END_TURN_RATE`` end-turn exploration as ``planner_pv2_tiles_va_t9_explore``, for the
    T13 self-play data (experiments/value-data-t13.json). Composition only: the exploration draw happens first in the
    actions phase, setup settlements fall through to ``PlacementValuePlanner``, everything else to T9."""


# T14 data (experiments/value-data-t14.json): explore-wrapped name -> the policy it wraps. The wrapper is the one
# ``planner_pv2_tiles_va_p1_explore`` uses, ``ExploreEndTurnPlanner`` placed first in the method order (``compose_explore``).
EXPLORE_POLICIES = {
    'planner_pv2_tiles_va_p1_oh_et_explore': 'planner_pv2_tiles_va_p1_oh_et',      # served P1+E+T (#115, #119)
    'planner_pv2_tiles_p1et_t12dev_explore': 'planner_pv2_tiles_p1et_t12dev',      # P1+E+T on the T12 DEV net (#120)
}


def compose_explore(base):
    """``base`` (a built ``ValueArmPlanner`` policy) with ``ExploreEndTurnPlanner``'s seeded end-turn exploration
    composed in front of its own class, exactly as ``ExploreP1Planner`` = (``ExploreEndTurnPlanner``,
    ``PlacementValuePlanner``): the draw happens first in the actions phase, on the base's own rng, and an exploring
    end goes through the base's own ``_end_of_turn_offer`` (so P1+E+T's T offers); every other decision is the base's.

    The base is built by its own constructor (weights, pins and admission checks unchanged) and then re-classed, so
    the rng it hands on is the one a direct ``ExploreP1Planner``-style construction would hold. ``explored`` counts
    the decisions the draw took; a caller reads it before and after ``choose`` to flag exploring actions."""
    cls = type(base)
    if not isinstance(base, ValueArmPlanner):
        raise TypeError(f'{cls.__name__}: end-turn exploration composes only onto a ValueArmPlanner policy')
    if isinstance(base, ExploreEndTurnPlanner):
        raise TypeError(f'{cls.__name__} already explores')
    explore_cls = type(f'Explore{cls.__name__}', (ExploreEndTurnPlanner, cls),
                       {'ARM': cls.ARM, '__module__': cls.__module__, '__doc__': f'{cls.__name__} with seeded end-turn exploration (compose_explore).'})
    base.__class__ = explore_cls
    base.explored = 0
    return base


def make(arm, rng=None):
    if arm == 'p1':
        return PlacementValuePlanner(rng)
    if arm == 't9_explore':
        return ExploreEndTurnPlanner(rng)
    if arm == 'p1_explore':
        return ExploreP1Planner(rng)
    if arm not in ARMS:
        raise ValueError(f'unknown value arm {arm}')
    return type(f'ValueArm_{arm}', (ValueArmPlanner,), {'ARM': arm})(rng)
