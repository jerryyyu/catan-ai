"""Differential gate for performance-only changes (shengji rule: identical seeded histories).

Plays seeded self-play games of a policy and prints one SHA-256 per game over the
complete action sequence, winner and turn count, plus their combined hash and the
wall time. Run it under the reference source and under the optimized source
(``PYTHONPATH=<snapshot>/src``) and require the combined hashes to be equal.

    PYTHONPATH=<src> CATAN_ENGINE=python .venv/bin/python scripts/trace_hash.py \
        --policy planner_offer_accept --seed 2690000 --games 16

``--tiles-dtype float32`` loads every bot's tiles value nets in float32 (add CATAN_TILES_ACCEL=1 under Cython for
the Accelerate kernel) and records the dtype and kernels in the output; without it nothing changes.
"""
import argparse
import contextlib
import hashlib
import json
import time


def float32_identity(bot):
    """Identity keys for an opt-in float32 bot, empty for float64 (so float64 records stay byte-identical).

    A float32 run is a distinct producer: name the precision of the actions net and the setup net and the kernel
    each ran on (``accelerate`` = the native ``_tiles_accel`` forward under CATAN_TILES_ACCEL=1, else ``numpy``)."""
    nets = {'tiles': getattr(bot, 'net', None), 'setup': getattr(bot, 'setup_net', None)}
    if not any(getattr(n, 'dtype_name', None) == 'float32' for n in nets.values()):
        return {}
    out = {}
    for label, net in nets.items():
        if getattr(net, 'dtype_name', None) is None:
            continue
        out[f'{label}_dtype'] = net.dtype_name
        out[f'{label}_kernel'] = 'accelerate' if getattr(net, '_native_engine', None) is not None else 'numpy'
    return out


def main():
    from catan_ai.bots import make_policy
    from catan_ai.engine import Game
    from catan_ai.observation import Observation
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', default='planner_offer_accept')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--games', type=int, default=16)
    parser.add_argument('--tiles-dtype', choices=('float64', 'float32'), help='opt-in tiles value-net precision')
    args = parser.parse_args()
    scope = contextlib.nullcontext
    if args.tiles_dtype is not None:
        from catan_ai.tiles_value import use_tiles_dtype
        scope = lambda: use_tiles_dtype(args.tiles_dtype)  # noqa: E731
    started = time.monotonic()
    combined = hashlib.sha256()
    for seed in range(args.seed, args.seed + args.games):
        game = Game.new([f'{args.policy}-{i}' for i in range(4)], seed)
        with scope():
            bots = [make_policy(args.policy, seed * 17 + i + 1) for i in range(4)]
        digest = hashlib.sha256()
        while game.winner is None and game.turn < 1000:
            seat = game.current
            action = bots[seat].choose(Observation.for_policy(game, seat, bots[seat]), seat)
            digest.update(json.dumps([seat, action], sort_keys=True).encode())
            game.apply(seat, action)
        digest.update(json.dumps([game.winner, game.turn]).encode())
        combined.update(digest.digest())
    out = {'policy': args.policy, 'seed': args.seed, 'games': args.games,
           'combined_sha256': combined.hexdigest(), 'seconds': round(time.monotonic() - started, 2)}
    if args.tiles_dtype is not None:
        out['tiles_dtype'] = args.tiles_dtype
        out.update(float32_identity(bots[0]))
    print(json.dumps(out))


if __name__ == '__main__':
    main()
