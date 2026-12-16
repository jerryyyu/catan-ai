"""Action-trace hashes of seeded games, for speed-only and cross-engine parity checks.

Each game puts POLICY in seat 0 and ``planner_offer_accept`` in the other seats; the hash covers every
(seat, action) in order. Prints JSON {policy: {seed: [sha16, winner, turns], 'seconds': s}}.

    uv run --with numpy python scripts/trace_parity.py planner_offer_accept,planner_pv2_tiles 4100001,4100002

POLICY is a ``bots.make_policy`` name or ``tiles_ref:<stem>``: the tiles-value reference policy, i.e.
``planner_pv2_tiles_va_<arm>`` (``value_arms_serving.ValueArmPlanner``: ``planner_pv2_tiles_buyfix`` scored by a
tiles net) with the net replaced by the pinned export ``<stem>`` (a ``value_swap_seat.PINS`` key, hash-checked before
it loads). Same class, constructor and RNG as the make_policy name, so it runs the same engine and tiles-scoring code
on whichever pinned net the host carries (``bind_cython_checkpoint.parity_policies``).
"""
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))
TILES_REF = 'tiles_ref:'


def tiles_reference(stem, seed):
    """``planner_pv2_tiles_va_*`` on the pinned net ``stem``: ``ValueArmPlanner.__init__`` without its arm checks."""
    from catan_ai.local_checkpoint import select_parameter_checkpoint
    from catan_ai.purchase_scoring import PVSearchTilesBuyFixPlanner
    from catan_ai.unified_planner import AcceptanceOfferPlanner
    from scripts.value_swap_seat import load_net
    select_parameter_checkpoint()   # as bots.make_policy
    net = load_net(stem)            # pins checked before the planner is built
    bot = PVSearchTilesBuyFixPlanner.__new__(PVSearchTilesBuyFixPlanner)
    AcceptanceOfferPlanner.__init__(bot, random.Random(seed))
    bot.net = net
    return bot


def build(pol, seed):
    if pol.startswith(TILES_REF):
        return tiles_reference(pol[len(TILES_REF):], seed)
    from catan_ai.bots import make_policy
    return make_policy(pol, seed)


def main(policies, seeds):
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    out = {}
    for pol in policies:
        out[pol] = {}
        t0 = time.time()
        for s in seeds:
            game = Game.new([pol] + ['planner_offer_accept'] * 3, s)
            bots = [build(pol, s)] + [build('planner_offer_accept', s + i) for i in (1, 2, 3)]
            h = hashlib.sha256()
            while game.winner is None and game.turn < 1000:
                seat = game.current
                a = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
                h.update(json.dumps([seat, a], sort_keys=True).encode())
                game.apply(seat, a)
            out[pol][s] = [h.hexdigest()[:16], game.winner, game.turn]
        out[pol]['seconds'] = round(time.time() - t0, 1)
    return out


if __name__ == '__main__':
    print(json.dumps(main(sys.argv[1].split(','), [int(s) for s in sys.argv[2].split(',')])))
