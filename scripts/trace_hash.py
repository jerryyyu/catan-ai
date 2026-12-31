"""Differential gate for performance-only changes: identical seeded histories.

Plays seeded self-play games of a policy and prints one SHA-256 over every game's action sequence, winner and turn
count. Run it under the reference source and under the changed source and require equal ``combined_sha256``:

    PYTHONPATH=<src> CATAN_ENGINE=python .venv/bin/python scripts/trace_hash.py \
        --policy planner_offer_accept --seed 2690000 --games 16

``--tiles-dtype float32`` loads the tiles nets in float32 (CATAN_TILES_ACCEL=1 under Cython for the Accelerate
kernel) and records the dtype and kernels in the output.
"""
from pathlib import Path
import sys
import argparse
import hashlib
import json
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src')]



def float32_identity(bot):
    """Precision and kernel of a float32 bot's nets; empty for float64, so those records stay byte-identical."""
    nets = {'tiles': getattr(bot, 'net', None), 'setup': getattr(bot, 'setup_net', None)}
    if not any(getattr(n, 'dtype_name', None) == 'float32' for n in nets.values()):
        return {}
    out = {}
    for label, net in nets.items():
        if getattr(net, 'dtype_name', None) is not None:
            out[f'{label}_dtype'] = net.dtype_name
            out[f'{label}_kernel'] = 'accelerate' if getattr(net, '_native_engine', None) is not None else 'numpy'
    return out


def traces(policy, seed, games, dtype=None):
    """(per-game trace SHA-256 hex digests, the last game's first bot) of seeded self-play games."""
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    from catan_ai.tiles_value import use_tiles_dtype
    digests, bots = [], []
    for s in range(seed, seed + games):
        game = Game.new([f'{policy}-{i}' for i in range(4)], s)
        with use_tiles_dtype(dtype):
            bots = [make_policy(policy, s * 17 + i + 1) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        digests.append(digest.hexdigest())
    return digests, bots[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', default='planner_offer_accept')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--games', type=int, default=16)
    parser.add_argument('--tiles-dtype', choices=('float64', 'float32'), help='opt-in tiles value-net precision')
    args = parser.parse_args()
    started = time.monotonic()
    digests, bot = traces(args.policy, args.seed, args.games, args.tiles_dtype)
    combined = hashlib.sha256(b''.join(map(bytes.fromhex, digests))).hexdigest()
    out = {'policy': args.policy, 'seed': args.seed, 'games': args.games,
           'combined_sha256': combined, 'seconds': round(time.monotonic() - started, 2)}
    if args.tiles_dtype is not None:
        out |= {'tiles_dtype': args.tiles_dtype} | float32_identity(bot)
    print(json.dumps(out))


if __name__ == '__main__':
    main()
