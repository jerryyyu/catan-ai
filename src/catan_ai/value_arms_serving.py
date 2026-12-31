"""The planners scored by a released value-net export: T9 for the turn (``planner_pv2_tiles_va_t9``), P1 for the
opening settlements (``planner_pv2_tiles_va_p1``), and T12s, which ``openhex_tuned`` puts in T9's place.

Weights are local artifacts (``checkpoints/value_tiles_va_<arm>.npz``); only their meta files are committed.
"""
from pathlib import Path

from .purchase_scoring import PVSearchTilesBuyFixPlanner
from .unified_planner import AcceptanceOfferPlanner

CHECKPOINTS = Path(__file__).resolve().parents[2] / 'checkpoints'
# arm -> the .pt SHA-256 its offline gate (T12s: its DEV self-screen) scored.
ARMS = {
    't9': 'db4bc28e01b37dd74f963ff3b8cddd7789a0f22e8ace1a0bc73f99541cc60c12',
    'p1': '95571cf567db6cc74a13fe790bd7372e748fa3b8e4f76fc8181a8368d4ecc4b0',
    't12s': '570f2b3db7d51c02ab67ecb16c890b06bd8507a0e1f186b05d332f42d89bbb6e',
}
# arm -> the npz SHA-256 of the released export. The .pt label is declared by the export's own metadata, so another
# export carrying that label would pass without this pin.
RELEASE_NPZ = {
    't9': 'a20be3e112c900653f73ec71aeda384f5ba6bcf36303fc189dcc7832fe8891a5',
    'p1': '6220b36f8ee2d1181c2aa17a0d943ad2344aa5a308012fe58f735a8aa3b67655',
    't12s': 'ce4d40a8f3fced3ef6fee01082f67c4a50dfc12e1e3374818588cbcad26a7b3e',
}


def load_arm(arm):
    """The released net of ``arm``; raises on any other bytes."""
    from .tiles_value import load_tiles_value_net
    net = load_tiles_value_net(CHECKPOINTS / f'value_tiles_va_{arm}')
    if net.meta.get('pt_sha256') != ARMS[arm] or net.meta.get('value_arm') != arm:
        raise ValueError(f'value_tiles_va_{arm}: exported from {net.meta.get("pt_sha256")}, the gate scored {ARMS[arm]}')
    if net.meta.get('npz_sha256') != RELEASE_NPZ[arm]:
        raise ValueError(f'value_tiles_va_{arm}: npz {net.meta.get("npz_sha256")} is not the released export '
                         f'{RELEASE_NPZ[arm]}')
    return net


class ValueArmPlanner(PVSearchTilesBuyFixPlanner):
    """PV search scored by the released net of ``ARM``, or by ``net`` when a seat brings its own."""

    ARM = 't9'

    def __init__(self, rng=None, net=None):
        AcceptanceOfferPlanner.__init__(self, rng)
        self.net = load_arm(self.ARM) if net is None else net


class PlacementValuePlanner(ValueArmPlanner):
    """``planner_pv2_tiles_va_p1``: the T9 candidate (served) with its two setup settlements chosen by the P1 value net
    (experiments/placement-value.json, offline PASS) over the afterstate of each legal vertex, instead of the fitted
    economic score. Everything else, including the actions-phase value net (T9), is the served bot's, so a screen of
    this policy measures placement alone. Setup has no hidden hands, so the chooser's world is exact."""

    def __init__(self, rng=None, net=None):
        super().__init__(rng, net)
        self.setup_net = load_arm('p1')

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
    from .encoding import encode_world
    legal = view.legal_actions(seat)
    world = bot._world(view)
    world.setup_index = view.setup_index
    world.pending_setup_vertex = view.pending_setup_vertex
    rows = []
    for action in legal:
        child = world.clone(copy_seats=(seat,))
        child.apply(seat, action)
        rows.append(encode_world(child, seat))
    return legal, rows
